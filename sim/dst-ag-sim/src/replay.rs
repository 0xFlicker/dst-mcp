//! Replay export (JSON compatible with `sim/viewer/index.html`) and loaders for
//! `.local/human-demos/*.jsonl` and `.local/guardian-fight-01/*-trace.json`.

use std::fmt::Write;
use std::fs;
use std::path::Path;

use crate::config::{engine_fingerprint, obs_schema_hash, ENGINE_NAME, ENGINE_VERSION};
use crate::json::{self, escape_str, fmt_f32};
use crate::latency::VerbAction;
use crate::player::HandItem;
use crate::ArenaEnv;

#[derive(Clone, Debug)]
pub struct ReplayEvent {
    pub sim_t: f32,
    pub kind: String,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct ReplayFrame {
    pub json: String,
}

#[derive(Clone, Debug)]
pub struct SimReplay {
    pub label: String,
    pub seed: u64,
    pub ticks_per_step: u32,
    pub rtt_mean_ms: f32,
    pub outcome: String,
    pub frames: Vec<String>,
    pub events: Vec<ReplayEvent>,
    pub arena_center: (f32, f32),
    pub arena_half: (f32, f32),
    pub dropper_web: Option<(f32, f32, f32)>,
    pub pillars_init: Vec<(u32, f32, f32)>,
    pub flowers: Vec<(f32, f32, f32)>,
}

impl SimReplay {
    pub fn start(label: &str, env: &ArenaEnv) -> Self {
        let pillars_init = env
            .arena
            .pillars
            .iter()
            .filter(|p| p.permanent)
            .map(|p| (p.id, p.x, p.z))
            .collect();
        let flowers = env
            .arena
            .flowers
            .iter()
            .map(|f| (f.x, f.z, f.radius))
            .collect();
        Self {
            label: label.to_string(),
            seed: env.seed,
            ticks_per_step: env.config.effective_ticks_per_step(),
            rtt_mean_ms: env.latency.episode_mean_ms(),
            outcome: "in_progress".to_string(),
            frames: Vec::new(),
            events: Vec::new(),
            arena_center: (env.arena.center_x, env.arena.center_z),
            arena_half: (env.arena.half_x, env.arena.half_z),
            dropper_web: if env.arena.dropper_web.active {
                Some((
                    env.arena.dropper_web.x,
                    env.arena.dropper_web.z,
                    crate::config::DROPPERWEB_CREEP_RADIUS,
                ))
            } else {
                None
            },
            pillars_init,
            flowers,
        }
    }

    pub fn record_event(&mut self, sim_t: f32, kind: impl Into<String>, detail: impl Into<String>) {
        self.events.push(ReplayEvent {
            sim_t,
            kind: kind.into(),
            detail: detail.into(),
        });
    }

    pub fn capture_frame(&mut self, env: &ArenaEnv, move_dir: u8, verb: VerbAction, note: &str) {
        let p = &env.player;
        let ag = &env.ag;
        let mut s = String::with_capacity(512);
        let _ = write!(s, "{{\"sim_t\":");
        fmt_f32(&mut s, env.sim_time());
        let _ = write!(
            s,
            ",\"tick\":{},\"lc\":{},\"p\":{{\"x\":",
            env.tick,
            if p.dead { "\"ghost\"" } else { "\"in_game\"" }
        );
        fmt_f32(&mut s, p.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, p.z);
        s.push_str(",\"hp\":");
        fmt_f32(&mut s, p.hp);
        s.push_str(",\"hun\":");
        fmt_f32(&mut s, p.hunger);
        s.push_str(",\"san\":");
        fmt_f32(&mut s, p.sanity);
        let hands_str = match p.hands {
            HandItem::None => "null",
            HandItem::Hambat => "\"hambat\"",
            HandItem::Lantern => "\"lantern\"",
            HandItem::Torch => "\"torch\"",
        };
        let _ = write!(
            s,
            ",\"mv\":{},\"busy\":{},\"atk\":{},\"lit\":{},\"lval\":",
            p.moving,
            p.is_busy(),
            p.swing_active,
            p.in_light
        );
        fmt_f32(&mut s, p.light_val);
        let _ = write!(s, ",\"vis_r\":");
        fmt_f32(&mut s, p.vis_radius);
        let _ = write!(s, ",\"glow_rem\":");
        fmt_f32(&mut s, p.glow_rem);
        let _ = write!(s, ",\"anim\":\"{}\",\"frame\":{},\"hands\":{},\"hambat_pct\":", p.anim_name(), p.anim_frame(), hands_str);
        fmt_f32(&mut s, p.hambat_freshness);
        s.push_str(",\"lantern_pct\":");
        fmt_f32(&mut s, p.lantern_pct());
        s.push_str(",\"head\":\"footballhat\",\"head_pct\":");
        fmt_f32(&mut s, p.head_pct());
        let _ = write!(
            s,
            ",\"hats\":{},\"torch_cnt\":{},\"glow_cnt\":{},\"blue_cnt\":{},\"bulb_cnt\":{},\"grass_cnt\":{},\"twigs_cnt\":{},\"skin_cnt\":{},\"phase\":",
            p.total_hats(),
            p.torch_cnt(),
            p.glow_cnt,
            p.blue_cnt,
            p.bulb_cnt,
            p.grass_cnt,
            p.twigs_cnt,
            p.skin_cnt
        );
        escape_str(&mut s, if note.is_empty() { verb.name() } else { note });
        let _ = write!(s, ",\"move_dir\":{},\"verb\":\"{}\"}},\"ag\":{{\"x\":", move_dir, verb.name());
        fmt_f32(&mut s, ag.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, ag.z);
        s.push_str(",\"rot\":");
        fmt_f32(&mut s, ag.rot_rad.to_degrees());
        s.push_str(",\"hp\":");
        fmt_f32(&mut s, ag.hp);
        let _ = write!(
            s,
            ",\"anim\":\"{}\",\"frame\":{},\"p2\":{},\"atk\":{},\"dead\":{},\"leap_locked\":{},\"leap_tx\":",
            ag.state.anim_name(),
            ag.anim_frame(),
            ag.phase2,
            ag.state.is_attack_active(),
            ag.state == crate::guardian::AgState::Dead,
            ag.leap_locked
        );
        fmt_f32(&mut s, ag.leap_tx);
        s.push_str(",\"leap_tz\":");
        fmt_f32(&mut s, ag.leap_tz);
        s.push_str(",\"ring2\":");
        s.push_str(if ag.ring2_active { "true" } else { "false" });
        s.push_str("},\"pillars\":[");
        for (i, pl) in env.arena.pillars.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let prefab = if pl.permanent { "pillar_ruins" } else { "ruins_cavein_obstacle" };
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"{}\",\"x\":", pl.id, prefab);
            fmt_f32(&mut s, pl.x);
            s.push_str(",\"y\":");
            fmt_f32(&mut s, pl.y);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, pl.z);
            let _ = write!(
                s,
                ",\"anim\":\"{}\",\"barrier\":{},\"pt\":{},\"r\":",
                pl.anim_name(),
                pl.barrier,
                pl.player_passthrough
            );
            fmt_f32(&mut s, pl.player_radius);
            s.push_str(",\"cd\":");
            fmt_f32(&mut s, pl.cooldown);
            s.push('}');
        }
        s.push_str("],\"shadows\":[");
        for (i, sh) in env.shadows.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"{}\",\"x\":", sh.id, sh.kind.prefab());
            fmt_f32(&mut s, sh.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, sh.z);
            s.push_str(",\"hp\":");
            fmt_f32(&mut s, sh.hp);
            let _ = write!(
                s,
                ",\"anim\":\"{}\",\"frame\":{},\"atk\":{},\"atk_el\":",
                sh.anim_name(),
                sh.anim_frame(),
                sh.attacking
            );
            fmt_f32(&mut s, sh.atk_elapsed);
            let _ = write!(s, ",\"can_hit\":{}}}", p.can_see_point(&env.arena, ag.fire_pos(), sh.x, sh.z));
        }
        // Emit living spider_dropper mobs alongside shadows (matching live demo JSONL format)
        // so the HTML5 replay viewer renders them seamlessly.
        let mut sh_len = env.shadows.len();
        for sp in &env.spiders {
            if sp.hp <= 0.0 {
                continue;
            }
            if sh_len > 0 {
                s.push(',');
            }
            sh_len += 1;
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"spider_dropper\",\"x\":", sp.id);
            fmt_f32(&mut s, sp.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, sp.z);
            s.push_str(",\"hp\":");
            fmt_f32(&mut s, sp.hp);
            let _ = write!(
                s,
                ",\"anim\":\"{}\",\"frame\":{},\"atk\":{},\"can_hit\":{}}}",
                sp.anim_name(),
                sp.atk_ticks,
                sp.attacking,
                sp.drop_rem <= 0.0 && p.can_see_point(&env.arena, ag.fire_pos(), sp.x, sp.z)
            );
        }
        s.push_str("],\"tentacles\":[");
        for (i, tn) in env.tentacles.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"{}\",\"x\":", tn.id, tn.prefab());
            fmt_f32(&mut s, tn.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, tn.z);
            let _ = write!(s, ",\"anim\":\"{}\",\"atk\":{}}}", tn.anim_name(), tn.is_attacking());
        }
        s.push_str("],\"lights\":[");
        let mut first_l = true;
        if let Some(gl) = &p.ground_lantern {
            s.push_str("{\"id\":\"lantern\",\"prefab\":\"lantern\",\"x\":");
            fmt_f32(&mut s, gl.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, gl.z);
            s.push_str(",\"r\":");
            fmt_f32(&mut s, if gl.lit && p.lantern_fuel > 0.0 { p.lantern_radius() } else { 0.0 });
            s.push('}');
            first_l = false;
        }
        for gt in &env.arena.ground_torches {
            if gt.fuel <= 0.0 {
                continue;
            }
            if !first_l {
                s.push(',');
            }
            first_l = false;
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"torch\",\"x\":", gt.id);
            fmt_f32(&mut s, gt.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, gt.z);
            s.push_str(",\"r\":");
            fmt_f32(&mut s, gt.radius);
            s.push('}');
        }
        for fl in &env.arena.flowers {
            let eff_r = if fl.is_burning() {
                fl.radius.max(crate::config::FLOWER_CAVE_FIRE_LIGHT_RADIUS)
            } else {
                fl.radius
            };
            if eff_r <= 0.05 {
                continue;
            }
            if !first_l {
                s.push(',');
            }
            first_l = false;
            let _ = write!(s, "{{\"id\":\"{}\",\"prefab\":\"flower_cave\",\"x\":", fl.id);
            fmt_f32(&mut s, fl.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, fl.z);
            s.push_str(",\"r\":");
            fmt_f32(&mut s, eff_r);
            s.push('}');
        }
        s.push_str("]");
        if let Some((cx, cz)) = env.chest_pos {
            s.push_str(",\"chest\":{\"x\":");
            fmt_f32(&mut s, cx);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, cz);
            let _ = write!(s, ",\"clear\":{},\"opened\":{}}}", env.chest_clear_of_tentacles(), env.chest_opened);
        }
        s.push('}');
        self.frames.push(s);
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.frames.len() * 600 + 512);
        out.push_str("{\"format\":\"dst_ag_sim_replay\",\"engine\":");
        escape_str(&mut out, ENGINE_NAME);
        out.push_str(",\"version\":");
        escape_str(&mut out, ENGINE_VERSION);
        let _ = write!(
            out,
            ",\"obs_schema_hash\":\"{:016x}\",\"engine_fingerprint\":\"{:016x}\",\"label\":",
            obs_schema_hash(),
            engine_fingerprint()
        );
        escape_str(&mut out, &self.label);
        let _ = write!(out, ",\"seed\":{},\"ticks_per_step\":{},\"rtt_mean_ms\":", self.seed, self.ticks_per_step);
        fmt_f32(&mut out, self.rtt_mean_ms);
        out.push_str(",\"outcome\":");
        escape_str(&mut out, &self.outcome);
        out.push_str(",\"arena\":{\"cx\":");
        fmt_f32(&mut out, self.arena_center.0);
        out.push_str(",\"cz\":");
        fmt_f32(&mut out, self.arena_center.1);
        out.push_str(",\"hx\":");
        fmt_f32(&mut out, self.arena_half.0);
        out.push_str(",\"hz\":");
        fmt_f32(&mut out, self.arena_half.1);
        if let Some((wx, wz, wr)) = self.dropper_web {
            out.push_str(",\"dropper_web\":{\"x\":");
            fmt_f32(&mut out, wx);
            out.push_str(",\"z\":");
            fmt_f32(&mut out, wz);
            out.push_str(",\"r\":");
            fmt_f32(&mut out, wr);
            out.push('}');
        }
        out.push_str("},\"events\":[");
        for (i, ev) in self.events.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"sim_t\":");
            fmt_f32(&mut out, ev.sim_t);
            out.push_str(",\"kind\":");
            escape_str(&mut out, &ev.kind);
            out.push_str(",\"detail\":");
            escape_str(&mut out, &ev.detail);
            out.push('}');
        }
        out.push_str("],\"frames\":[");
        for (i, f) in self.frames.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(f);
        }
        out.push_str("]}");
        out
    }

    pub fn write_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_json())
    }
}

// ---------------------------------------------------------------------------
// Loaders for live `.local/human-demos/*.jsonl` and heuristic `*-trace.json`
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DemoRpc {
    pub rpc: String,
    pub x: Option<f32>,
    pub z: Option<f32>,
    pub action: Option<String>,
    pub target_prefab: Option<String>,
    pub recipe: Option<String>,
}

#[derive(Clone, Debug)]
pub struct DemoFrame {
    pub sim_t: f32,
    pub px: f32,
    pub pz: f32,
    pub hp: f32,
    pub hun: f32,
    pub san: f32,
    pub hands: Option<String>,
    pub head_pct: Option<f32>,
    pub in_light: bool,
    pub ag_pos: Option<(f32, f32)>,
    pub ag_anim: Option<String>,
    pub ag_p2: bool,
    pub ag_dead: bool,
    pub shadows_count: usize,
    pub tentacles_count: usize,
    pub rpcs: Vec<DemoRpc>,
}

pub fn load_human_demo_jsonl(path: &Path) -> Result<Vec<DemoFrame>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut frames = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = json::parse(trimmed)
            .map_err(|e| format!("{}:{}: {e}", path.display(), ln + 1))?;
        let p = match val.get("p") {
            Some(p) => p,
            None => continue,
        };
        let sim_t = val
            .get_f32("sim_t")
            .or_else(|| val.get_f32("t"))
            .ok_or_else(|| format!("{}:{}: missing finite 'sim_t'/'t'", path.display(), ln + 1))?;
        let px = match p.get_f32("x") {
            Some(v) => v,
            None => continue,
        };
        let pz = match p.get_f32("z") {
            Some(v) => v,
            None => continue,
        };
        let ag = val.get("ag");
        let ag_pos = ag.and_then(|a| Some((a.get_f32("x")?, a.get_f32("z")?)));
        let ag_anim = ag.and_then(|a| a.get_str("anim").map(str::to_string));
        let ag_p2 = ag.and_then(|a| a.get_bool("p2")).unwrap_or(false);
        let ag_dead = ag.and_then(|a| a.get_bool("dead")).unwrap_or(false);
        let mut rpcs = Vec::new();
        if let Some(arr) = val.get_array("rpcs") {
            for r in arr {
                if let Some(name) = r.get_str("rpc") {
                    let target_prefab = r
                        .get("target")
                        .and_then(|t| t.get_str("prefab"))
                        .map(str::to_string);
                    rpcs.push(DemoRpc {
                        rpc: name.to_string(),
                        x: r.get_f32("x"),
                        z: r.get_f32("z"),
                        action: r.get_str("action").map(str::to_string),
                        target_prefab,
                        recipe: r.get_str("recipe").map(str::to_string),
                    });
                }
            }
        }
        frames.push(DemoFrame {
            sim_t,
            px,
            pz,
            hp: p.get_f32("hp").unwrap_or(0.0),
            hun: p.get_f32("hun").unwrap_or(0.0),
            san: p.get_f32("san").unwrap_or(0.0),
            hands: p.get_str("hands").map(str::to_string),
            head_pct: p.get_f32("head_pct"),
            in_light: p.get_bool("lit").unwrap_or(true),
            ag_pos,
            ag_anim,
            ag_p2,
            ag_dead,
            shadows_count: val.get_array("shadows").map_or(0, |a| a.len()),
            tentacles_count: val.get_array("tentacles").map_or(0, |a| a.len()),
            rpcs,
        });
    }
    Ok(frames)
}

#[derive(Clone, Debug)]
pub struct HeuristicSample {
    pub t_sec: f32,
    pub hp: f32,
    pub hunger: f32,
    pub sanity: f32,
    pub px: f32,
    pub pz: f32,
    pub in_light: bool,
    pub head_pct: Option<f32>,
    pub hats: Option<u32>,
    pub hands: Option<String>,
    pub mino_dist: f32,
    pub mino_dead: bool,
    pub phase: String,
    pub attempts: u32,
}

#[derive(Clone, Debug)]
pub struct HeuristicTrace {
    pub outcome: String,
    pub samples: Vec<HeuristicSample>,
}

pub fn load_heuristic_trace_json(path: &Path) -> Result<HeuristicTrace, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let val = json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let outcome = val.get_str("outcome").unwrap_or("unknown").to_string();
    let arr = val
        .get_array("samples")
        .ok_or_else(|| format!("{}: missing 'samples' array", path.display()))?;
    let mut t0: Option<f64> = None;
    let mut prev_t_ms: Option<f64> = None;
    let mut samples = Vec::with_capacity(arr.len());
    for (idx, s) in arr.iter().enumerate() {
        let req_f64 = |key: &str| -> Result<f64, String> {
            let v = s
                .get_f64(key)
                .ok_or_else(|| format!("{}: sample[{idx}] missing numeric '{key}'", path.display()))?;
            if !v.is_finite() {
                return Err(format!("{}: sample[{idx}] non-finite '{key}'", path.display()));
            }
            Ok(v)
        };
        let req_f32 = |key: &str| -> Result<f32, String> {
            let v = s
                .get_f32(key)
                .ok_or_else(|| format!("{}: sample[{idx}] missing finite f32 '{key}'", path.display()))?;
            Ok(v)
        };
        let t_ms = req_f64("t")?;
        if let Some(prev) = prev_t_ms {
            if t_ms < prev {
                return Err(format!(
                    "{}: sample[{idx}] non-monotonic timestamp {t_ms} < {prev}",
                    path.display()
                ));
            }
        }
        prev_t_ms = Some(t_ms);
        let base = *t0.get_or_insert(t_ms);
        let t_sec = ((t_ms - base) / 1000.0) as f32;
        if !t_sec.is_finite() {
            return Err(format!("{}: sample[{idx}] non-finite elapsed time", path.display()));
        }
        let in_light = s
            .get_bool("in_light")
            .ok_or_else(|| format!("{}: sample[{idx}] missing boolean 'in_light'", path.display()))?;
        let mino_dead = match s.get("mino_dead") {
            None | Some(json::Value::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                format!("{}: sample[{idx}] invalid boolean 'mino_dead'", path.display())
            })?,
        };
        let mino_dist = if mino_dead {
            s.get_f32("mino_dist").unwrap_or(0.0)
        } else {
            s.get_f32("mino_dist").unwrap_or(f32::NAN)
        };
        let parse_opt_u32 = |key: &str| -> Result<Option<u32>, String> {
            match s.get(key) {
                None | Some(json::Value::Null) => Ok(None),
                Some(v) => {
                    let n = v.as_f64().ok_or_else(|| {
                        format!("{}: sample[{idx}] invalid '{key}' value", path.display())
                    })?;
                    if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > (u32::MAX as f64) {
                        return Err(format!(
                            "{}: sample[{idx}] non-integral or out-of-range '{key}' value ({n})",
                            path.display()
                        ));
                    }
                    Ok(Some(n as u32))
                }
            }
        };
        let hats = parse_opt_u32("hats")?;
        let attempts = parse_opt_u32("attempts")?.unwrap_or(0);
        samples.push(HeuristicSample {
            t_sec,
            hp: req_f32("hp")?,
            hunger: req_f32("hunger")?,
            sanity: req_f32("sanity")?,
            px: req_f32("px")?,
            pz: req_f32("pz")?,
            in_light,
            head_pct: s.get_f32("head_pct"),
            hats,
            hands: s.get_str("hands").map(str::to_string),
            mino_dist,
            mino_dead,
            phase: s.get_str("phase").unwrap_or("unknown").to_string(),
            attempts,
        });
    }
    Ok(HeuristicTrace { outcome, samples })
}
