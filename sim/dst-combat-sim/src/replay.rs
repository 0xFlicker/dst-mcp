//! JSON replay exporter (`format: "dst_combat_sim_replay"`, `schema_version: "combat_v1"`)
//! aligned 1:1 with `sim/combat_viewer/index.html` & `sim/combat_viewer/README.md`.

use std::fmt::Write;
use std::fs;
use std::path::Path;

use crate::arena::{
    ARCH_CAVES_BUNNY_VILLAGE, ARCH_CAVES_FUNGAL, ARCH_CAVES_LABYRINTH_BRIDGE, ARCH_CAVES_MUD,
    ARCH_CAVES_RUINS_ROOM, ARCH_CAVES_STALAGMITE, ARCH_SURFACE_COAST, ARCH_SURFACE_FOREST,
    ARCH_SURFACE_OPEN_FIELD, ARCH_SURFACE_PIG_VILLAGE, ARCH_SURFACE_ROAD, ARCH_SURFACE_ROCKY,
    ARCH_SURFACE_SAVANNA, ARCH_SURFACE_SPIDER_NEST, ARCH_SURFACE_SWAMP,
};
use crate::config::*;
use crate::hazards::ProjectileKind;
use crate::json::{escape_str, fmt_f32};
use crate::latency::PolicyAction;
use crate::mobs::MobState;
use crate::scenarios::scenario_def;
use crate::CombatEnv;

#[derive(Clone, Debug)]
pub struct ReplayEvent {
    pub sim_t: f32,
    pub kind: String,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct SimReplay {
    pub label: String,
    pub scenario_name: String,
    pub scenario_id: u32,
    pub seed: u64,
    pub rtt_mean_ms: f32,
    pub ticks_per_step: u32,
    pub outcome: String,
    pub arena_json: String,
    pub frames: Vec<String>,
    pub events: Vec<ReplayEvent>,
}

fn archetype_name(a: u8) -> &'static str {
    match a {
        ARCH_SURFACE_OPEN_FIELD => "surface_open_field",
        ARCH_SURFACE_COAST => "surface_coast",
        ARCH_SURFACE_ROAD => "surface_road",
        ARCH_SURFACE_FOREST => "surface_forest",
        ARCH_SURFACE_ROCKY => "surface_rocky",
        ARCH_SURFACE_SAVANNA => "surface_savanna",
        ARCH_SURFACE_SWAMP => "surface_swamp",
        ARCH_SURFACE_PIG_VILLAGE => "surface_pig_village",
        ARCH_SURFACE_SPIDER_NEST => "surface_spider_nest",
        ARCH_CAVES_MUD => "caves_mud",
        ARCH_CAVES_FUNGAL => "caves_fungal",
        ARCH_CAVES_STALAGMITE => "caves_stalagmite",
        ARCH_CAVES_RUINS_ROOM => "caves_ruins_room",
        ARCH_CAVES_LABYRINTH_BRIDGE => "caves_labyrinth_bridge",
        ARCH_CAVES_BUNNY_VILLAGE => "caves_bunny_village",
        _ => "surface_open_field",
    }
}

fn split_name(s: u8) -> &'static str {
    match s {
        0 => "train",
        1 => "val",
        2 => "test",
        _ => "train",
    }
}

fn source_name(s: u8) -> &'static str {
    match s {
        0 => "map_dataset_10k",
        1 => "worldgen_save",
        _ => "procedural_benchmark",
    }
}

fn write_u64_grid_hex(out: &mut String, grid: &[u64; 64]) {
    out.push('[');
    for (i, &row) in grid.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"0x{:016x}\"", row);
    }
    out.push(']');
}

fn serialize_arena_json(env: &CombatEnv) -> String {
    let rec = env.arena.record();
    let mut s = String::with_capacity(8192);
    let _ = write!(
        s,
        "{{\"id\":{},\"split\":\"{}\",\"shard\":\"{}\",\"source\":\"{}\",\"archetype\":\"{}\",\"size_u\":",
        rec.id,
        split_name(rec.split),
        if rec.shard == 0 { "surface" } else { "caves" },
        source_name(rec.source),
        archetype_name(rec.archetype)
    );
    fmt_f32(&mut s, rec.size_u);
    s.push_str(",\"grid_res\":");
    fmt_f32(&mut s, rec.grid_res);
    s.push_str(",\"origin_x\":");
    fmt_f32(&mut s, rec.origin_x);
    s.push_str(",\"origin_z\":");
    fmt_f32(&mut s, rec.origin_z);
    s.push_str(",\"passable_grid\":");
    write_u64_grid_hex(&mut s, &rec.passable_grid);
    s.push_str(",\"road_grid\":");
    write_u64_grid_hex(&mut s, &rec.road_grid);
    s.push_str(",\"web_grid\":");
    write_u64_grid_hex(&mut s, &rec.web_grid);

    s.push_str(",\"obstacles\":[");
    for (i, o) in env.arena.obstacles().iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{{\"id\":\"{i}\",\"x\":");
        fmt_f32(&mut s, o.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, o.z);
        s.push_str(",\"r\":");
        fmt_f32(&mut s, o.radius);
        let _ = write!(s, ",\"kind\":{},\"flags\":{}}}", o.kind, o.flags);
    }
    s.push_str("],\"lights\":[");
    let mut light_written = 0usize;
    for l in env.arena.lights() {
        if light_written > 0 {
            s.push(',');
        }
        light_written += 1;
        s.push_str("{\"x\":");
        fmt_f32(&mut s, l.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, l.z);
        s.push_str(",\"r\":");
        fmt_f32(&mut s, l.radius);
        let _ = write!(s, ",\"kind\":{},\"flags\":{}}}", l.kind, l.flags);
    }
    for &(lx, lz, lr, lkind) in &env.arena.extra_lights {
        if light_written > 0 {
            s.push(',');
        }
        light_written += 1;
        s.push_str("{\"x\":");
        fmt_f32(&mut s, lx);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, lz);
        s.push_str(",\"r\":");
        fmt_f32(&mut s, lr);
        let _ = write!(s, ",\"kind\":{},\"flags\":0}}", lkind);
    }
    s.push_str("],\"webs\":[");
    for (i, w) in env.arena.webs().iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"x\":");
        fmt_f32(&mut s, w.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, w.z);
        s.push_str(",\"r\":");
        fmt_f32(&mut s, w.radius);
        let _ = write!(s, ",\"kind\":{},\"flags\":{}}}", w.kind, w.flags);
    }
    s.push_str("]}");
    s
}

impl SimReplay {
    pub fn start(label: &str, env: &CombatEnv) -> Self {
        let def = scenario_def(env.scenario_id);
        Self {
            label: label.to_string(),
            scenario_name: def.name.to_string(),
            scenario_id: env.scenario_id,
            seed: env.seed,
            rtt_mean_ms: env.latency.episode_mean_ms(),
            ticks_per_step: env.config.effective_ticks_per_step(),
            outcome: "ongoing".to_string(),
            arena_json: serialize_arena_json(env),
            frames: Vec::with_capacity(256),
            events: Vec::with_capacity(32),
        }
    }

    pub fn record_event(&mut self, sim_t: f32, kind: impl Into<String>, detail: impl Into<String>) {
        self.events.push(ReplayEvent {
            sim_t,
            kind: kind.into(),
            detail: detail.into(),
        });
    }

    pub fn capture_frame(&mut self, env: &CombatEnv, action: PolicyAction, reward: f32) {
        let p = &env.player;
        let rec = env.arena.record();
        let meta = &env.last_obs_meta;
        let mut s = String::with_capacity(2048);

        s.push_str("{\"sim_t\":");
        fmt_f32(&mut s, env.sim_time());
        let _ = write!(
            s,
            ",\"tick\":{},\"step\":{},\"lc\":{},\"world\":{{\"shard\":\"{}\",\"phase\":\"{}\",\"full_moon\":false,\"nightmare_phase\":\"{}\"}}",
            env.tick,
            env.step_count,
            if p.dead { "\"ghost\"" } else { "\"in_game\"" },
            if rec.shard == 0 { "surface" } else { "caves" },
            if env.arena.needs_light { "night" } else { "day" },
            if env.arena.nightmare_wild { "wild" } else { "calm" },
        );

        // goal
        let _ = write!(s, ",\"goal\":{{\"mode\":{},\"target_ids\":[", env.goal.mode as u8);
        let mut first_g = true;
        for m in &env.mobs {
            if m.is_goal_target && m.alive() {
                if !first_g {
                    s.push(',');
                }
                first_g = false;
                let _ = write!(s, "\"{}\"", m.id);
            }
        }
        s.push_str("],\"flee_dx\":");
        fmt_f32(&mut s, env.goal.flee_dx);
        s.push_str(",\"flee_dz\":");
        fmt_f32(&mut s, env.goal.flee_dz);
        let rem_s = (env.goal.max_ticks.saturating_sub(env.tick as u32) as f32) * DT;
        let _ = write!(
            s,
            ",\"has_flee_bearing\":{},\"heal_allowed\":{},\"allow_panflute\":{},\"allow_incombat_craft\":{},\"preserve_backpack\":{},\"time_budget_rem\":",
            env.goal.has_flee_bearing,
            env.goal.heal_allowed,
            env.goal.allow_panflute,
            env.goal.allow_incombat_craft,
            env.goal.preserve_backpack
        );
        fmt_f32(&mut s, rem_s);
        s.push('}');

        // player `p`
        s.push_str(",\"p\":{\"x\":");
        fmt_f32(&mut s, p.x);
        s.push_str(",\"z\":");
        fmt_f32(&mut s, p.z);
        s.push_str(",\"vx\":");
        fmt_f32(&mut s, p.vx);
        s.push_str(",\"vz\":");
        fmt_f32(&mut s, p.vz);
        s.push_str(",\"rot_rad\":");
        fmt_f32(&mut s, p.rot_rad);
        s.push_str(",\"hp\":");
        fmt_f32(&mut s, p.hp);
        s.push_str(",\"max_hp\":150.0,\"hun\":");
        fmt_f32(&mut s, p.hunger);
        s.push_str(",\"san\":");
        fmt_f32(&mut s, p.sanity);
        s.push_str(",\"wetness\":");
        fmt_f32(&mut s, p.wetness);
        s.push_str(",\"coldness\":");
        fmt_f32(&mut s, p.coldness);
        let _ = write!(
            s,
            ",\"in_cold_chill\":{},\"electrocuted\":{},\"frozen\":{},\"taking_fire_dmg\":{},\"mv\":{},\"busy\":{},\"atk\":{},\"flinching\":{},\"crafting\":{},\"on_road\":{},\"on_web\":{},\"lit\":{},\"lval\":",
            p.chill_rem > 0.0,
            p.electrocute_ticks > 0,
            p.frozen_ticks > 0,
            p.taking_fire_dmg,
            p.moving,
            p.is_busy(),
            p.swing_active,
            p.is_flinching(),
            p.craft_kind.is_some(),
            p.on_road,
            p.on_web,
            p.in_light
        );
        fmt_f32(&mut s, p.light_val);
        s.push_str(",\"vis_r\":");
        fmt_f32(&mut s, p.vis_radius);
        s.push_str(",\"glow_rem\":");
        fmt_f32(&mut s, p.glow_rem);
        let _ = write!(s, ",\"needs_light\":{},\"dark_elapsed\":", env.arena.needs_light);
        fmt_f32(&mut s, p.dark_timer);
        let hands_json = match p.hands.prefab() {
            Some(pr) => format!("\"{pr}\""),
            None => "null".to_string(),
        };
        let head_json = if p.slurper_on_head {
            "\"slurper\"".to_string()
        } else if p.head_insulated {
            "\"eyebrellahat\"".to_string()
        } else if let Some(ha) = p.head_armor {
            format!("\"{}\"", ha.kind.prefab())
        } else {
            "null".to_string()
        };
        let body_json = if let Some(ba) = p.body_armor {
            format!("\"{}\"", ba.kind.prefab())
        } else if p.wearing_backpack {
            "\"backpack\"".to_string()
        } else if p.wearing_yellowamulet {
            "\"yellowamulet\"".to_string()
        } else if p.body_insulated {
            "\"raincoat\"".to_string()
        } else {
            "null".to_string()
        };
        let _ = write!(
            s,
            ",\"anim\":\"{}\",\"frame\":{},\"hands\":{},\"hands_pct\":",
            p.anim_name(),
            p.swing_ticks,
            hands_json
        );
        fmt_f32(&mut s, p.eq_weapon_pct());
        let _ = write!(s, ",\"head\":{},\"head_pct\":", head_json);
        fmt_f32(&mut s, p.head_pct());
        let _ = write!(s, ",\"body\":{},\"body_pct\":", body_json);
        fmt_f32(&mut s, p.body_pct());
        let _ = write!(
            s,
            ",\"slurper_head\":{},\"wearing_backpack\":{},\"is_insulated\":{},\"inv\":{{\"panflute_uses\":{},\"quick_heal_cnt\":{},\"slow_heal_cnt\":{},\"torch_cnt\":{},\"has_lantern\":{},\"lantern_pct\":",
            p.slurper_on_head,
            p.wearing_backpack,
            p.is_insulated(),
            p.panflute_uses,
            p.quick_heal_cnt(),
            p.slow_heal_cnt(),
            p.torch_cnt(),
            p.has_lantern_carried
        );
        fmt_f32(&mut s, p.lantern_pct());
        let _ = write!(s, ",\"carrying_meat\":{}}},\"rays16\":[", p.carrying_meat());
        for i in 0..NUM_RAYS {
            if i > 0 {
                s.push(',');
            }
            s.push('[');
            for j in 0..RAY_FEAT_DIM {
                if j > 0 {
                    s.push(',');
                }
                fmt_f32(&mut s, meta.rays16[i][j]);
            }
            s.push(']');
        }
        s.push_str("]}");

        // action
        let (mdx, mdz) = PolicyAction::move_vec(action.move_dir).unwrap_or((0.0, 0.0));
        let target_slot_json = match action.verb.pointer_slot().or_else(|| action.verb.loot_slot()) {
            Some(sl) => format!("{sl}"),
            None => "null".to_string(),
        };
        let target_id_json = if action.target_guid != 0 {
            format!("\"{}\"", action.target_guid)
        } else {
            "null".to_string()
        };
        let _ = write!(s, ",\"action\":{{\"move\":{},\"move_dx\":", action.move_dir);
        fmt_f32(&mut s, mdx);
        s.push_str(",\"move_dz\":");
        fmt_f32(&mut s, mdz);
        let _ = write!(
            s,
            ",\"verb\":{},\"verb_name\":\"{}\",\"target_slot\":{},\"target_id\":{}}}",
            action.verb as u8,
            action.verb.name(),
            target_slot_json,
            target_id_json
        );

        // reward & receipts
        s.push_str(",\"reward\":");
        fmt_f32(&mut s, reward);
        s.push_str(",\"cum_reward\":");
        fmt_f32(&mut s, env.cum_reward);
        s.push_str(",\"hit_receipts\":[");
        for (i, hr) in env.step_hit_receipts.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"kind\":\"{}\",\"target_id\":\"{}\",\"dmg\":",
                hr.kind, hr.target_id
            );
            fmt_f32(&mut s, hr.dmg);
            let _ = write!(s, ",\"killed\":{}}}", hr.killed);
        }
        s.push_str("],\"destroyed_obstacles\":[");
        let mut first_d = true;
        let obs_cnt = env.arena.obstacles().len().min(256);
        for oi in 0..obs_cnt {
            if env.arena.is_obstacle_destroyed(oi) {
                if !first_d {
                    s.push(',');
                }
                first_d = false;
                let _ = write!(s, "\"{oi}\"");
            }
        }
        s.push_str("]");

        // mobs (ordered by `meta.slot_mob_idx` so slot numbers match obs!)
        s.push_str(",\"mobs\":[");
        let mut burn_buf = [(0.0f32, 0.0f32, 0.0f32); 16];
        let bn = crate::obs::collect_burning_mob_lights(&env.mobs, &mut burn_buf);
        for slot in 0..meta.slot_count {
            if slot > 0 {
                s.push(',');
            }
            let m = &env.mobs[meta.slot_mob_idx[slot] as usize];
            let can_see = p.can_see_point(&env.arena, &env.hazards, &burn_buf[..bn], m.x, m.z);
            let can_atk = can_see && m.can_be_targeted(p);
            let fleeing = m.species.is_bunnyman() && (m.hp / m.max_hp) < BUNNYMAN_FLEE_HP_FRAC;
            let _ = write!(
                s,
                "{{\"slot\":{},\"id\":\"{}\",\"species_id\":{},\"prefab\":\"{}\",\"x\":",
                slot,
                m.id,
                m.species as u8,
                m.species.prefab()
            );
            fmt_f32(&mut s, m.x);
            s.push_str(",\"z\":");
            fmt_f32(&mut s, m.z);
            s.push_str(",\"vx\":");
            fmt_f32(&mut s, m.vx);
            s.push_str(",\"vz\":");
            fmt_f32(&mut s, m.vz);
            s.push_str(",\"rot_rad\":");
            fmt_f32(&mut s, m.rot_rad);
            s.push_str(",\"phys_r\":");
            fmt_f32(&mut s, m.phys_radius());
            let _ = write!(
                s,
                ",\"anim\":\"{}\",\"anim_state\":{},\"state_elapsed\":",
                m.raw_anim_name(),
                m.unified_anim as u8
            );
            fmt_f32(&mut s, m.state_elapsed);
            s.push_str(",\"secs_since_last_attack\":");
            fmt_f32(&mut s, m.obs_secs_since_last_attack);
            let _ = write!(
                s,
                ",\"frame\":{},\"is_goal_target\":{},\"targeting\":{},\"hostile\":{},\"can_attack\":{},\"can_see\":{},\"atk\":{},\"burning\":{},\"sleeping\":{},\"variant\":{},\"fleeing\":{},\"debug_hp\":",
                m.state_ticks,
                m.is_goal_target,
                m.targeting_player(),
                m.is_hostile_to_player(p),
                can_atk,
                can_see,
                m.is_attack_tag,
                m.is_burning_tag,
                m.is_sleeping_tag,
                m.is_variant_special,
                fleeing
            );
            fmt_f32(&mut s, m.hp);
            s.push_str(",\"debug_max_hp\":");
            fmt_f32(&mut s, m.max_hp);
            s.push('}');
        }
        s.push_str("],\"hazards\":[");
        let mut first_h = true;
        let mut write_h = |s: &mut String,
                           id: &str,
                           kind: HazardKind,
                           prefab: &str,
                           x: f32,
                           z: f32,
                           vx: f32,
                           vz: f32,
                           r: f32,
                           dmg: bool,
                           light: bool,
                           inter: bool,
                           active: bool,
                           age: f32| {
            if !first_h {
                s.push(',');
            }
            first_h = false;
            let _ = write!(
                s,
                "{{\"id\":\"{id}\",\"kind\":{},\"prefab\":\"{prefab}\",\"x\":",
                kind as u8
            );
            fmt_f32(s, x);
            s.push_str(",\"z\":");
            fmt_f32(s, z);
            s.push_str(",\"vx\":");
            fmt_f32(s, vx);
            s.push_str(",\"vz\":");
            fmt_f32(s, vz);
            s.push_str(",\"r\":");
            fmt_f32(s, r);
            let _ = write!(
                s,
                ",\"damaging\":{dmg},\"light\":{light},\"interactable\":{inter},\"active\":{active},\"age\":"
            );
            fmt_f32(s, age);
            s.push_str(",\"can_see\":true}");
        };
        for pr in &env.hazards.projectiles {
            if pr.alive && pr.hidden_rem <= 0.0 {
                let (k, pf) = match pr.kind {
                    ProjectileKind::SpitterSpit => (HazardKind::SpitterSpit, "spider_web_spit"),
                    ProjectileKind::MonkeyPoop => (HazardKind::MonkeyPoop, "monkeyprojectile"),
                };
                write_h(&mut s, &format!("p{}", pr.id), k, pf, pr.x, pr.z, pr.vx, pr.vz, pr.hitdist + 0.5, true, false, false, true, pr.age_secs);
            }
        }
        for hp in &env.hazards.horn_pincers {
            if hp.alive && !hp.clashing {
                write_h(&mut s, &format!("h{}", hp.id), HazardKind::RuinsNightmareHorn, "ruinsnightmare_horn_attack", hp.x, hp.z, hp.dir_x * hp.speed, hp.dir_z * hp.speed, 1.75, true, false, false, true, hp.age_secs);
            }
        }
        for br in &env.hazards.bishop_reticles {
            if br.alive {
                write_h(&mut s, &format!("br{}", br.id), HazardKind::BishopTargetFx, "bishop_targeting_fx", br.x, br.z, 0.0, 0.0, 2.5, true, false, false, true, br.age_secs);
            }
        }
        for bb in &env.hazards.bishop_blasts {
            if bb.alive {
                write_h(&mut s, &format!("bb{}", bb.id), HazardKind::BishopBlastFx, "bishop_charge2_fx", bb.x, bb.z, 0.0, 0.0, 2.5, bb.active_ticks > 0, true, false, bb.active_ticks > 0, bb.age_secs);
            }
        }
        for m in &env.mobs {
            if m.alive() && matches!(m.species, SpeciesId::Rook | SpeciesId::RookNightmare) && matches!(m.state, MobState::RookPawLoop | MobState::RookCharge) {
                let fc = m.rot_rad.cos();
                let fs = m.rot_rad.sin();
                write_h(&mut s, &format!("rk{}", m.id), HazardKind::RookChargeLane, "rook_charge_lane", m.x + 6.0 * fc, m.z + 6.0 * fs, 16.0 * fc, 16.0 * fs, 2.5, true, false, false, m.state == MobState::RookCharge, m.state_elapsed);
            }
        }
        for f in &env.hazards.fires {
            if f.alive {
                write_h(&mut s, &format!("f{}", f.id), HazardKind::HoundfireOrFire, "houndfire", f.x, f.z, 0.0, 0.0, 3.0, true, true, false, true, f.age_secs);
            }
        }
        if let Some(gl) = &p.ground_lantern {
            write_h(&mut s, &format!("gl{}", gl.id), HazardKind::DroppedLantern, "lantern", gl.x, gl.z, 0.0, 0.0, if gl.lit { p.lantern_radius() } else { 0.0 }, false, gl.lit, true, gl.lit, gl.age_secs);
        }
        for gt in &env.hazards.ground_torches {
            if gt.fuel > 0.0 {
                write_h(&mut s, &format!("gt{}", gt.id), HazardKind::GroundTorch, "torch", gt.x, gt.z, gt.vx, gt.vz, gt.radius, false, true, gt.landed, gt.landed, gt.age_secs);
            }
        }
        for g in &env.hazards.loot {
            if g.alive {
                write_h(&mut s, &format!("lt{}", g.id), HazardKind::DroppedGear, g.item.prefab(), g.x, g.z, 0.0, 0.0, 0.5, false, false, true, true, g.age_secs);
            }
        }
        s.push_str("],\"loot\":[");
        let mut first_l = true;
        for slot in 0..meta.loot_count {
            if let Some(g) = env.hazards.loot.get(meta.loot_idx[slot] as usize) {
                if !g.alive {
                    continue;
                }
                if !first_l {
                    s.push(',');
                }
                first_l = false;
                let _ = write!(
                    s,
                    "{{\"slot\":{},\"id\":\"{}\",\"kind\":{},\"prefab\":\"{}\",\"x\":",
                    slot,
                    g.id,
                    g.kind as u8,
                    g.item.prefab()
                );
                fmt_f32(&mut s, g.x);
                s.push_str(",\"z\":");
                fmt_f32(&mut s, g.z);
                let _ = write!(
                    s,
                    ",\"urgent\":{},\"wanted\":{},\"edible\":{},\"age\":",
                    g.is_urgent, g.is_wanted, g.edible_by_mobs
                );
                fmt_f32(&mut s, g.age_secs);
                s.push('}');
            }
        }
        s.push_str("],\"rpcs\":[]}");

        // Synthesize replay events from hit receipts
        for hr in &env.step_hit_receipts {
            if hr.killed && hr.kind == "mob_hit" {
                self.record_event(env.sim_time(), "kill", format!("Killed {} (-{:.0})", hr.target_id, hr.dmg));
            } else {
                self.record_event(env.sim_time(), hr.kind, format!("{} -{:.1}", hr.target_id, hr.dmg));
            }
        }
        self.frames.push(s);
    }

    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.arena_json.len() + self.frames.len() * 1400 + 512);
        out.push_str("{\"format\":\"dst_combat_sim_replay\",\"schema_version\":\"combat_v2\",\"label\":");
        escape_str(&mut out, &self.label);
        out.push_str(",\"scenario\":");
        escape_str(&mut out, &self.scenario_name);
        let _ = write!(out, ",\"scenario_id\":{},\"seed\":{},\"ticks_per_step\":{},\"rtt_mean_ms\":", self.scenario_id, self.seed, self.ticks_per_step);
        fmt_f32(&mut out, self.rtt_mean_ms);
        out.push_str(",\"outcome\":");
        escape_str(&mut out, &self.outcome);
        let _ = write!(
            out,
            ",\"engine_fingerprint\":\"0x{:016x}\",\"obs_schema_hash\":\"0x{:016x}\",\"arena\":",
            engine_fingerprint(),
            obs_schema_hash()
        );
        out.push_str(&self.arena_json);
        out.push_str(",\"frames\":[");
        for (i, f) in self.frames.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(f);
        }
        out.push_str("],\"events\":[");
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
