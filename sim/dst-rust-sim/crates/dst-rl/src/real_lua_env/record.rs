//! One private, staged replay. Only client tensors cross the actor boundary.
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;

use super::*;
use crate::sim_bridge::{
    check_replay_destination_no_clobber, decision_v2, frame_extras, StagedReplay,
};
use dst_replay::{ReplayMetadata, ReplayReader, ReplayWriter};
use dst_sim::replay_bridge::{build_static_world, shard_to_replay};
use serde_json::json;

#[derive(clap::Args)]
pub struct RecordPolicy {
    #[arg(long)]
    scenario: String,
    #[arg(long, value_parser = ["overworld", "caves"])]
    shard: Option<String>,
    #[arg(long, default_value_t = 1_000_000)]
    seed: u64,
    #[arg(long, default_value_t=600, value_parser=clap::value_parser!(u32).range(1..))]
    max_steps: u32,
    #[arg(long)]
    scripts_zip: PathBuf,
    #[arg(long)]
    data_dir: Option<String>,
    #[arg(long)]
    arena_bank: Option<String>,
    #[arg(long, default_value_t = 55.0)]
    rtt_mean_ms: f32,
    #[arg(long, default_value_t = 25.0)]
    rtt_jitter_ms: f32,
    #[arg(long)]
    replay: PathBuf,
    /// Optional explicit telemetry sidecar path (defaults to `<stem>.rl.jsonl.zst`).
    #[arg(long)]
    telemetry: Option<PathBuf>,
    #[arg(long, default_value = "policy")]
    policy_name: String,
    #[arg(long)]
    checkpoint_step: Option<u64>,
    #[arg(long)]
    torch_toss_skill: Option<bool>,
}

#[derive(Deserialize)]
struct Response {
    #[serde(flatten)]
    action: NativeAction,
    value: Option<f32>,
    entropy: f32,
    log_prob: f32,
    move_probs: [f32; 9],
    verb_probs: [f32; 9],
    #[serde(default)]
    p_win: Option<f32>,
    #[serde(default)]
    p_death_5s: Option<f32>,
    #[serde(default)]
    expected_dmg_5s: Option<f32>,
}

const MAX_REPLY: u64 = 64 * 1024;

fn read_reply(input: &mut impl BufRead) -> io::Result<Response> {
    let mut line = String::new();
    let n = input.take(MAX_REPLY + 1).read_line(&mut line)?;
    if n as u64 > MAX_REPLY {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "policy reply exceeds 64 KiB",
        ));
    }
    if !line.ends_with('\n') {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "policy disconnected",
        ));
    }
    Ok(serde_json::from_str(&line)?)
}

fn publish_pair_with_hook(
    stage: StagedReplay,
    side: StagedReplay,
    after_replay: impl FnOnce(&Path),
) -> Result<(), RlError> {
    check_replay_destination_no_clobber(stage.dest_path(), &[])?;
    check_replay_destination_no_clobber(side.dest_path(), &[])?;
    let replay = stage.publish()?;
    after_replay(&replay);
    side.publish().map_err(|error| {
        RlError::Pool(format!(
            "{error} (verified replay retained at {})",
            replay.display()
        ))
    })?;
    Ok(())
}

fn publish_pair(stage: StagedReplay, side: StagedReplay) -> Result<(), RlError> {
    publish_pair_with_hook(stage, side, |_| {})
}

enum TelemetrySink {
    Plain(io::BufWriter<std::fs::File>),
    Zstd(zstd::stream::write::Encoder<'static, io::BufWriter<std::fs::File>>),
}

impl TelemetrySink {
    fn create(staged_path: &Path, dest_path: &Path) -> io::Result<Self> {
        let file = std::fs::File::create_new(staged_path)?;
        let buf = io::BufWriter::new(file);
        if dest_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zst"))
        {
            Ok(Self::Zstd(zstd::stream::write::Encoder::new(buf, 3)?))
        } else {
            Ok(Self::Plain(buf))
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            Self::Plain(mut w) => w.flush(),
            Self::Zstd(enc) => {
                let mut inner = enc.finish()?;
                inner.flush()
            }
        }
    }
}

impl Write for TelemetrySink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(w) => w.write(buf),
            Self::Zstd(w) => w.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(w) => w.flush(),
            Self::Zstd(w) => w.flush(),
        }
    }
}

impl RecordPolicy {
    pub fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        self.record(io::stdin().lock(), io::stdout().lock())
    }

    fn record(
        self,
        mut input: impl BufRead,
        mut output: impl Write,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.replay.extension().and_then(|s| s.to_str()) != Some("dstreplay") {
            return Err("expected .dstreplay output".into());
        }
        let telemetry = self
            .telemetry
            .unwrap_or_else(|| self.replay.with_extension("rl.jsonl.zst"));
        let stage = StagedReplay::create(self.replay.clone(), &[])?;
        let side = StagedReplay::create(telemetry.clone(), &[])?;
        let options = PoolOptions {
            num_envs: 1,
            scenario: if self.shard.as_deref() == Some("caves") {
                2
            } else {
                0
            },
            shard: self.shard,
            real_lua: true,
            seed: self.seed,
            scenario_mix: Some(vec![self.scenario.clone()]),
            data_dir: self.data_dir,
            arena_bank_path: self.arena_bank,
            rtt_mean_ms: Some(self.rtt_mean_ms),
            rtt_jitter_ms: Some(self.rtt_jitter_ms),
            torch_toss_skill: self.torch_toss_skill,
            ..Default::default()
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&self.scripts_zip)?);
        let assets = RealLuaAssets::new(options, scripts)?;
        let mut env = RealLuaEnv::new(assets, 0)?;
        // Validation resets the constructed lane before taking the first
        // action. Mirror that lifecycle here: on a cold spawn, creating
        // Wilson changes the timing of perishable inventory updates.
        env.reset(Some(self.seed))?;
        if env.ticks_per_step() != 2 {
            return Err("record-policy requires exactly two ticks per step".into());
        }
        let latency = env.rpc.config();
        let recording_id = crate::sim_bridge::recording_id(self.seed);
        let meta = ReplayMetadata {
            recording_id: Some(recording_id.clone()),
            label: self.scenario.clone(),
            scenario_id: self.scenario.clone(),
            seed: self.seed,
            world_source: if let Some(id) = &env.guardian_room_id {
                format!("dst_guardian_rooms_v2:{id}")
            } else if env.assets.bank.is_some() {
                "DSTCA001".into()
            } else {
                "synthetic".into()
            },
            arena_archetype: Some(env.archetype.to_string()),
            shard: shard_to_replay(env.assets.shard),
            checkpoint_step: self.checkpoint_step,
            policy_name: self.policy_name,
            rtt_mean_ms: latency.rtt_mean_ms,
            rtt_jitter_ms: latency.rtt_jitter_ms,
            telemetry_sidecar: Some(
                telemetry
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
            ),
            source: Some("sim".into()),
            ..Default::default()
        };
        let world = build_static_world(&env.sim.host().state().borrow());
        let mut writer = ReplayWriter::create(stage.staged_path(), meta, world)?;
        let mut log = TelemetrySink::create(side.staged_path(), &telemetry)?;
        writeln!(
            log,
            "{}",
            json!({"type":"header","schema":"dst_native_v1_telemetry","version":2,
            "recording_id":recording_id,"scenario":self.scenario,"seed":self.seed,"tick_rate_hz":30,"ticks_per_step":env.ticks_per_step(),
            "checkpoint_step":self.checkpoint_step,"policy_kind":"deterministic",
            "has_torch_toss":env.view().player.has_torch_toss,
            "rtt_ms":latency.rtt_mean_ms,"obs_delay_ticks":latency.obs_delay_ticks})
        )?;
        let mut total = 0.0_f64;
        let mut outcome = "truncated";
        let mut prev_recipes: Option<serde_json::Value> = None;
        while env.steps < self.max_steps {
            let tick = env.sim.tick();
            let encoded = env.view().encode_native_v1();
            writeln!(
                output,
                "{}",
                json!({"type":"obs","step":env.steps,"tick":tick,
                "obs":encoded.obs,"ids":encoded.ids,"masks":encoded.masks})
            )?;
            output.flush()?;
            let reply = read_reply(&mut input)?;
            let action = reply.action;
            let mut row = decision_v2(&env.rpc, env.steps, tick, env.view(), action, &mut prev_recipes);
            let extras = frame_extras(env.view(), action)?;
            let ent_slots = extras.ent_slots.clone();
            env.sim.set_next_frame_extras(extras);
            // Hold only this decision's frames until its transition reward is known.
            let mut frame = env.sim.capture_replay_frame()?;
            env.sim
                .set_next_frame_extras(dst_sim::replay_bridge::FrameReplayExtras {
                    ent_slots,
                    ..Default::default()
                });
            let mut intermediate = None;
            let (reward, done) = env.step_episode(action, |sim| {
                if sim.tick() == tick + 1 {
                    intermediate = Some(sim.capture_replay_frame()?);
                }
                Ok(())
            })?;
            total += f64::from(reward);
            let snap = frame.rl_step.as_mut().unwrap();
            snap.reward = reward;
            snap.cum_reward = total as f32;
            let mut probs: Vec<_> = reply
                .verb_probs
                .iter()
                .enumerate()
                .map(|(i, &p)| (i as u16, p))
                .collect();
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            probs.truncate(4);
            snap.action_probs_top4 = probs;
            writer.push_frame(&frame)?;
            writer.push_frame(&intermediate.ok_or("missing intermediate tick")?)?;
            let round4 = |x: f32| (f64::from(x) * 10_000.0).round() / 10_000.0;
            let round5 = |x: f64| (x * 100_000.0).round() / 100_000.0;
            let move_probs: [f64; 9] = reply.move_probs.map(round4);
            let verb_probs: [f64; 9] = reply.verb_probs.map(round4);
            let mut policy = json!({
                "reward": round5(f64::from(reward)),
                "cum_reward": round5(total),
                "value": reply.value.map(round4),
                "entropy": round4(reply.entropy),
                "log_prob": round4(reply.log_prob),
                "move_probs": move_probs,
                "verb_probs": verb_probs,
            });
            for (k, v) in [
                ("p_win", reply.p_win),
                ("p_death_5s", reply.p_death_5s),
                ("expected_dmg_5s", reply.expected_dmg_5s),
            ] {
                if let Some(val) = v {
                    if !val.is_finite() {
                        return Err(format!("non-finite policy {k}").into());
                    }
                    policy[k] = json!(round4(val));
                }
            }
            row["policy"] = policy;
            writeln!(log, "{row}")?;
            if done {
                outcome = env
                    .last_terminal_outcome()
                    .ok_or("missing terminal outcome")?
                    .as_str();
                break;
            }
        }
        writer.push_frame(&env.sim.capture_replay_frame()?)?;
        let pass = matches!(outcome, "victory" | "survived");
        writer.set_outcome(outcome);
        writer.meta_mut().pass = Some(pass);
        writer.meta_mut().eval_metrics =
            Some([("return".into(), total), ("steps".into(), env.steps.into())].into());
        writer.finish()?;
        log.finish()?;
        let mut reader = ReplayReader::open(stage.staged_path())?;
        for i in 0..reader.total_ticks() {
            reader.frame_by_index(i)?;
        }
        drop(reader);
        publish_pair(stage, side)?;
        writeln!(
            output,
            "{}",
            json!({"type":"done","steps":env.steps,"return":total,
            "outcome":outcome,"pass":pass,"replay":self.replay,"telemetry":telemetry})
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guardian_record_requires_a_room_and_preserves_its_layout() {
        let Some(zip) = std::env::var_os("DST_SCRIPTS_ZIP") else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("guardian-room-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("fight.dstreplay");
        let bank = dir.join("rooms.json");
        let policy = |bank: Option<&Path>| RecordPolicy {
            scenario: "ancient_guardian".into(),
            shard: Some("caves".into()),
            seed: 193,
            max_steps: 1,
            scripts_zip: zip.clone().into(),
            data_dir: None,
            arena_bank: bank.map(|p| p.to_string_lossy().into_owned()),
            rtt_mean_ms: 55.,
            rtt_jitter_ms: 25.,
            torch_toss_skill: None,
            replay: path.clone(),
            telemetry: None,
            policy_name: "test".into(),
            checkpoint_step: None,
        };
        for bad in [None, Some(dir.join("test.json")), Some(bank.clone())] {
            std::fs::write(&bank, b"DSTCA001").unwrap();
            let err = policy(bad.as_deref()).record(&b""[..], Vec::new()).unwrap_err();
            let why = err.to_string();
            assert!(why.contains("Guardian") || why.contains("guardian") || why.contains("held-out"), "{why}");
            assert!(!path.exists());
        }
        std::fs::write(&bank, serde_json::to_vec(&guardian::test_bank()).unwrap()).unwrap();
        let idle = json!({"move_dir":0,"verb":0,"arg1":0,"arg2":0,"entropy":0,"log_prob":0,
                           "move_probs":vec![0.;9],"verb_probs":vec![0.;9]});
        let mut replies = Vec::new();
        policy(Some(&bank))
            .record(format!("{idle}\n").as_bytes(), &mut replies)
            .unwrap();
        let mut replay = ReplayReader::open(&path).unwrap();
        assert_eq!(replay.meta().world_source, format!("dst_guardian_rooms_v2:{}", "a".repeat(64)));
        let first = replay.frame_at(0).unwrap();
        let count = |name: &str| first.entities.iter().filter(|e| e.prefab == name).count();
        assert_eq!((count("minotaur"), count("pillar_ruins"), count("rabbithouse")), (1, 4, 0));
        assert_eq!((count("wall_ruins"), count("brokenwall_ruins")), (7, 6));
        let boss = first.entities.iter().find(|e| e.prefab == "minotaur").unwrap();
        assert_eq!((boss.pos.x, boss.pos.z), (2., 2.));
        assert!(!String::from_utf8(replies).unwrap().contains("dst_guardian_rooms"));
        drop(replay);
        std::fs::remove_file(path.with_extension("rl.jsonl.zst")).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(bank).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    fn read_telemetry_lines(path: &Path) -> Vec<serde_json::Value> {
        let raw = std::fs::read(path).unwrap();
        let text = if path.extension().and_then(|e| e.to_str()) == Some("zst") {
            let decoded = zstd::stream::decode_all(io::Cursor::new(raw)).unwrap();
            String::from_utf8(decoded).unwrap()
        } else {
            String::from_utf8(raw).unwrap()
        };
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .collect()
    }

    #[test]
    fn caves_scavenge_records_matching_identity_and_lantern_light() {
        let Some(zip) = std::env::var_os("DST_SCRIPTS_ZIP") else {
            return;
        };
        let path =
            std::env::temp_dir().join(format!("caves-record-{}.dstreplay", std::process::id()));
        let policy = RecordPolicy {
            scenario: "cv_s2_forage_caves".into(),
            shard: Some("caves".into()),
            seed: 193,
            max_steps: 2,
            scripts_zip: zip.clone().into(),
            data_dir: None,
            arena_bank: None,
            rtt_mean_ms: 0.,
            rtt_jitter_ms: 0.,
            torch_toss_skill: None,
            replay: path.clone(),
            telemetry: None,
            policy_name: "test".into(),
            checkpoint_step: None,
        };
        let line = json!({"move_dir":0,"verb":0,"arg1":0,"arg2":0,"entropy":0,"log_prob":0,"move_probs":vec![0.;9],"verb_probs":vec![0.;9]});
        let input = format!("{line}\n{line}\n");
        let mut output = Vec::new();
        policy.record(input.as_bytes(), &mut output).unwrap();
        let mut replay = ReplayReader::open(&path).unwrap();
        let side = path.with_extension("rl.jsonl.zst");
        assert_eq!(
            replay.meta().telemetry_sidecar.as_deref(),
            side.file_name().and_then(|s| s.to_str())
        );
        assert_eq!(replay.meta().source.as_deref(), Some("sim"));
        let rows = read_telemetry_lines(&side);
        let header = &rows[0];
        assert_eq!(header["version"], 2);
        // Compact v2: no duplicate top-level scalars & unchanged recipes omitted on step 1.
        assert!(rows[1].get("reward").is_none());
        assert!(rows[1].get("clr8").is_none());
        assert!(rows[1].get("recipes").is_some());
        if rows.len() > 2 {
            assert!(rows[2].get("recipes").is_none());
        }
        let initial: serde_json::Value =
            serde_json::from_slice(output.split(|&b| b == b'\n').next().unwrap()).unwrap();
        assert_eq!(replay.meta().shard, dst_replay::ReplayShard::Caves);
        assert_eq!(
            header["recording_id"].as_str().unwrap(),
            replay.meta().recording_id.as_deref().unwrap()
        );
        assert_eq!(initial["obs"][35], 1.0);
        assert_eq!(
            header["has_torch_toss"].as_bool().unwrap(),
            initial["obs"][50].as_f64().unwrap() > 0.5
        );

        // F-011: Verify both forced `torch_toss_skill` overrides persist accurately in header & obs[50],
        // and verify explicit `.rl.jsonl` telemetry path override writes uncompressed JSONL.
        for forced in [false, true] {
            let fpath = std::env::temp_dir().join(format!(
                "caves-record-toss-{forced}-{}.dstreplay",
                std::process::id()
            ));
            let fside = if forced {
                fpath.with_extension("rl.jsonl")
            } else {
                fpath.with_extension("rl.jsonl.zst")
            };
            let _ = std::fs::remove_file(&fpath);
            let _ = std::fs::remove_file(&fside);
            let fpolicy = RecordPolicy {
                scenario: "cv_s2_forage_caves".into(),
                shard: Some("caves".into()),
                seed: 193,
                max_steps: 1,
                scripts_zip: zip.clone().into(),
                data_dir: None,
                arena_bank: None,
                rtt_mean_ms: 0.,
                rtt_jitter_ms: 0.,
                torch_toss_skill: Some(forced),
                replay: fpath.clone(),
                telemetry: forced.then(|| fside.clone()),
                policy_name: "test".into(),
                checkpoint_step: None,
            };
            let mut fout = Vec::new();
            fpolicy.record(format!("{line}\n").as_bytes(), &mut fout).unwrap();
            let frows = read_telemetry_lines(&fside);
            let fheader = &frows[0];
            let finitial: serde_json::Value =
                serde_json::from_slice(fout.split(|&b| b == b'\n').next().unwrap()).unwrap();
            assert_eq!(fheader["has_torch_toss"].as_bool(), Some(forced));
            assert_eq!(finitial["obs"][50].as_f64(), Some(if forced { 1.0 } else { 0.0 }));
            let _ = std::fs::remove_file(&fpath);
            let _ = std::fs::remove_file(&fside);
        }
        assert_eq!(initial["obs"][32], 1.0);
        // The caves setup places a stationary lantern beside Wilson.
        assert_eq!(initial["obs"][25], 1.0);
        assert!((0.0..0.5).contains(&initial["obs"][26].as_f64().unwrap()));
        let even = replay.frame_at(0).unwrap();
        let odd = replay.frame_at(1).unwrap();
        assert!(even.entities.iter().any(|e| e.slot.is_some()));
        for e in even.entities.iter().filter(|e| e.slot.is_some()) {
            assert_eq!(
                odd.entities
                    .iter()
                    .find(|other| other.guid == e.guid)
                    .unwrap()
                    .slot,
                e.slot
            );
        }
        drop(replay);

        // Re-publish the verified pair while an unrelated writer wins the sidecar race.
        let a = StagedReplay::create(path.with_extension("race.dstreplay"), &[]).unwrap();
        let collision = path.with_extension("race.rl.jsonl");
        let b = StagedReplay::create(collision.clone(), &[]).unwrap();
        std::fs::rename(&path, a.staged_path()).unwrap();
        std::fs::rename(&side, b.staged_path()).unwrap();
        let result = publish_pair_with_hook(a, b, |_| {
            std::fs::File::create_new(&collision)
                .unwrap()
                .write_all(br#"{"type":"header","recording_id":"unrelated"}"#)
                .unwrap();
        });
        assert!(result.is_err());
        let path = path.with_extension("race.dstreplay");
        let retained = ReplayReader::open(&path).unwrap();
        assert_eq!(
            retained.meta().recording_id.as_deref(),
            header["recording_id"].as_str()
        );
        let foreign: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&collision).unwrap()).unwrap();
        assert_eq!(foreign["recording_id"], "unrelated");
        drop(retained);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(collision).unwrap();
    }

    #[test]
    fn rejects_invalid_recording_shards() {
        for (shard, scenario) in [
            ("invalid", "ow_s2_forage_scavenge"),
            ("caves", "spider_combat"),
            ("caves", "ow_s1_spider_zero_hit"),
            ("caves", "ow_s2_forage_scavenge"),
            ("overworld", "caves_survival"),
            ("overworld", "ancient_guardian"),
            ("overworld", "cv_s2_evade_ruins_disaster"),
        ] {
            let options = PoolOptions {
                real_lua: true,
                num_envs: 1,
                shard: Some(shard.into()),
                scenario_mix: Some(vec![scenario.into()]),
                ..Default::default()
            };
            assert!(scenarios(&options)
                .unwrap_err()
                .to_string()
                .contains("shard"));
        }
    }

    #[test]
    fn unfinished_scavenging_is_not_survival() {
        assert_eq!(
            Reward::default()
                .update(
                    Outcome(
                        false, false, 0., 0, 0., 0., 0, 0, 0, 0, 1, 0., 0., 0., 0, 150., 0, 0.0
                    ),
                    TaskMode::ForageSurvive,
                    true,
                    false,
                    true,
                    1.0,
                    RewardConfig {
                        scavenging: true,
                        ..RewardConfig::default()
                    },
                )
                .1
                .unwrap()
                .as_str(),
            "timeout"
        );
    }

    #[test]
    fn terminal_labels_ignore_large_final_damage() {
        for (won, expected) in [(false, "timeout"), (true, "victory")] {
            let (reward, terminal) = Reward::default().update(
                Outcome(
                    false,
                    won,
                    0.,
                    0,
                    120.,
                    0.,
                    4,
                    0,
                    0,
                    0,
                    0,
                    0.,
                    0.,
                    0.,
                    0,
                    30.,
                    0,
                    if won { 0.0 } else { 1.0 },
                ),
                TaskMode::FightClear,
                true,
                false,
                true,
                1.0,
                RewardConfig::default(),
            );
            assert!(if won { reward < 2.2 } else { reward <= -6.0 });
            assert_eq!(terminal.unwrap().as_str(), expected);
            assert_eq!(terminal.unwrap() as u8, if won { 1 } else { 4 });
        }
    }

    #[test]
    fn policy_reply_stops_at_limit_without_newline() {
        let mut input = io::Cursor::new(vec![b'x'; 100_000]);
        let err = read_reply(&mut input).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(input.position(), MAX_REPLY + 1);
    }

    #[test]
    fn failed_publication_leaves_only_the_conflicting_file() {
        let path =
            std::env::temp_dir().join(format!("record-pair-{}.dstreplay", std::process::id()));
        let side = path.with_extension("rl.jsonl");
        for conflict in [&path, &side] {
            let a = StagedReplay::create(path.clone(), &[]).unwrap();
            let b = StagedReplay::create(side.clone(), &[]).unwrap();
            for stage in [&a, &b] {
                std::fs::write(stage.staged_path(), "new").unwrap();
            }
            std::fs::File::create_new(conflict)
                .unwrap()
                .write_all(b"original")
                .unwrap();
            assert!(publish_pair(a, b).is_err());
            assert_eq!(std::fs::read(conflict).unwrap(), b"original");
            std::fs::remove_file(conflict).unwrap();
            assert!(!path.exists() && !side.exists());
        }
    }

    #[test]
    fn replacement_replay_survives_sidecar_failure() {
        let path = std::env::temp_dir().join(format!(
            "record-pair-replace-{}.dstreplay",
            std::process::id()
        ));
        let side = path.with_extension("rl.jsonl");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&side);
        let a = StagedReplay::create(path.clone(), &[]).unwrap();
        let b = StagedReplay::create(side.clone(), &[]).unwrap();
        std::fs::write(a.staged_path(), "staged-replay").unwrap();
        std::fs::write(b.staged_path(), "staged-sidecar").unwrap();
        let side_for_hook = side.clone();
        let result = publish_pair_with_hook(a, b, |published| {
            let tmp = published.with_extension("replacement");
            std::fs::write(&tmp, b"other-writer-replay").unwrap();
            std::fs::rename(&tmp, published).unwrap();
            std::fs::File::create_new(&side_for_hook)
                .unwrap()
                .write_all(b"concurrent-sidecar")
                .unwrap();
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"other-writer-replay");
        assert_eq!(std::fs::read(&side).unwrap(), b"concurrent-sidecar");
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&side).unwrap();
    }
}
