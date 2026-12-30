//! One private, staged replay. Only client tensors cross the actor boundary.
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use super::*;
use crate::sim_bridge::{decision, frame_extras, StagedReplay};
use dst_replay::{ReplayMetadata, ReplayReader, ReplayWriter};
use dst_sim::replay_bridge::{build_static_world, shard_to_replay};
use serde_json::json;

#[derive(clap::Args)]
pub struct RecordPolicy {
    #[arg(long)]
    scenario: String,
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
    #[arg(long, default_value = "policy")]
    policy_name: String,
    #[arg(long)]
    checkpoint_step: Option<u64>,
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
}

impl RecordPolicy {
    pub fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        if self.replay.extension().and_then(|s| s.to_str()) != Some("dstreplay") {
            return Err("expected .dstreplay output".into());
        }
        let telemetry = self.replay.with_extension("rl.jsonl");
        let stage = StagedReplay::create(self.replay.clone(), &[])?;
        let side = StagedReplay::create(telemetry.clone(), &[])?;
        let options = PoolOptions {
            num_envs: 1,
            real_lua: true,
            seed: self.seed,
            scenario_mix: Some(vec![self.scenario.clone()]),
            data_dir: self.data_dir,
            arena_bank_path: self.arena_bank,
            rtt_mean_ms: Some(self.rtt_mean_ms),
            rtt_jitter_ms: Some(self.rtt_jitter_ms),
            ..Default::default()
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&self.scripts_zip)?);
        let assets = RealLuaAssets::new(options, scripts)?;
        let mut env = RealLuaEnv::new(assets, 0)?;
        let latency = env.rpc.config();
        let meta = ReplayMetadata {
            label: self.scenario.clone(),
            scenario_id: self.scenario.clone(),
            seed: self.seed,
            world_source: if env.assets.bank.is_some() {
                "DSTCA001"
            } else {
                "synthetic"
            }
            .into(),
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
            ..Default::default()
        };
        let world = build_static_world(&env.sim.host().state().borrow());
        let mut writer = ReplayWriter::create(stage.staged_path(), meta, world)?;
        let mut log = io::BufWriter::new(std::fs::File::create_new(side.staged_path())?);
        writeln!(
            log,
            "{}",
            json!({"type":"header","schema":"dst_native_v1_telemetry","version":1,
            "scenario":self.scenario,"seed":self.seed,"tick_rate_hz":30,"ticks_per_step":env.ticks_per_step(),
            "checkpoint_step":self.checkpoint_step,"policy_kind":"deterministic",
            "rtt_ms":latency.rtt_mean_ms,"obs_delay_ticks":latency.obs_delay_ticks})
        )?;
        let mut input = io::stdin().lock().lines();
        let mut output = io::stdout().lock();
        let mut total = 0.0_f64;
        let mut outcome = "truncated";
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
            let reply: Response =
                serde_json::from_str(&input.next().ok_or("policy disconnected")??)?;
            let action = reply.action;
            let mut row = decision(&env.rpc, env.steps, tick, env.view(), action);
            env.sim
                .set_next_frame_extras(frame_extras(env.view(), action)?);
            // Hold only this decision's frames until its transition reward is known.
            let mut frame = env.sim.capture_replay_frame()?;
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
            row["policy"] = json!({"reward":reward,"cum_reward":total,"value":reply.value,
                "entropy":reply.entropy,"log_prob":reply.log_prob,"move_probs":reply.move_probs,
                "verb_probs":reply.verb_probs});
            for key in ["reward", "cum_reward", "value", "entropy"] {
                row[key] = row["policy"][key].clone();
            }
            writeln!(log, "{row}")?;
            if done {
                outcome = if reward <= -2.2 {
                    "death"
                } else if reward >= 2.2 {
                    "victory"
                } else if env.task.mode == TaskMode::ForageSurvive {
                    "survived"
                } else {
                    "timeout"
                };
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
        log.flush()?;
        drop(log);
        let mut reader = ReplayReader::open(stage.staged_path())?;
        for i in 0..reader.total_ticks() {
            reader.frame_by_index(i)?;
        }
        drop(reader);
        side.publish()?;
        stage.publish()?;
        writeln!(
            output,
            "{}",
            json!({"type":"done","steps":env.steps,"return":total,
            "outcome":outcome,"pass":pass,"replay":self.replay,"telemetry":telemetry})
        )?;
        Ok(())
    }
}
