//! Clean 100% client-visible scripted baseline policy (`combat_v1`) for Truth Gate Reachability
//! (Invariant 1) and apples-to-apples Behavior Runner benchmarking.
//!
//! Reads ONLY `(obs[840], move_mask[17], verb_mask[40])` — NEVER touches hidden server state!

use crate::config::*;
use crate::latency::{PolicyAction, VerbAction, COMPASS_16};

#[derive(Clone, Debug, Default)]
pub struct ScriptedBaseline {
    pub tick_counter: u32,
}

impl ScriptedBaseline {
    pub fn new() -> Self {
        Self { tick_counter: 0 }
    }

    /// Choose a strictly legal `(move_17, verb_40)` action from `obs[840]` and masks.
    pub fn act(
        &mut self,
        obs: &[f32; OBS_DIM],
        move_mask: &[bool; MOVE_ACTIONS],
        verb_mask: &[bool; VERB_ACTIONS],
    ) -> PolicyAction {
        self.tick_counter = self.tick_counter.wrapping_add(1);
        if !move_mask[0] && !verb_mask[0] {
            return PolicyAction::HOLD;
        }

        let hp = obs[0];
        let in_light = obs[14] > 0.5;
        let needs_light = obs[17] > 0.5;
        let slurper_head = obs[32] > 0.5;
        let is_evade = obs[OFF_GOAL + 3] > 0.5;
        let flee_dx = obs[OFF_GOAL + 4];
        let flee_dz = obs[OFF_GOAL + 5];
        let has_flee = obs[OFF_GOAL + 6] > 0.5;
        let hands_unarmed_or_lantern = obs[20] > 0.5 || obs[25] > 0.5;
        let hands_torch = obs[26] > 0.5;

        // Parse rays_16 clearance `[0]=ground_obs_clr, [1]=web_clr`
        let mut ray_clr = [1.0f32; 16];
        let mut ray_web = [1.0f32; 16];
        for i in 0..16 {
            let b = OFF_RAYS + i * RAY_FEAT_DIM;
            ray_clr[i] = obs[b];
            ray_web[i] = obs[b + 1];
        }

        // Helper: pick highest-scoring legal move direction aligned with desired `(dx, dz)` while respecting cliffs/obstacles/webs!
        let pick_safe_dir = |want_x: f32, want_z: f32, avoid_web: bool| -> u8 {
            let len = want_x.hypot(want_z);
            if len < 1e-3 {
                return 0;
            }
            let ux = want_x / len;
            let uz = want_z / len;
            let mut best_dir = 0u8;
            let mut best_score = -1e9f32;
            for i in 0..16 {
                let d_idx = i + 1;
                if !move_mask[d_idx] {
                    continue;
                }
                let (cx, cz) = COMPASS_16[i];
                let dot = cx * ux + cz * uz;
                let clr = ray_clr[i];
                let web_pen = if avoid_web && ray_web[i] < 0.25 { -0.4 } else { 0.0 };
                let wall_pen = if clr < 0.12 { -2.5 } else if clr < 0.25 { -0.8 } else { 0.0 };
                let score = dot + 0.55 * clr + wall_pen + web_pen;
                if score > best_score {
                    best_score = score;
                    best_dir = d_idx as u8;
                }
            }
            best_dir
        };

        // 1. Instant slurper head detachment (`0t`)!
        if slurper_head && verb_mask[VerbAction::DetachHead as usize] {
            return PolicyAction::new(0, VerbAction::DetachHead);
        }

        // 2. Scan visible hazards for immediate dodge vectors!
        let mut dodge_x = 0.0f32;
        let mut dodge_z = 0.0f32;
        let mut urgent_dodge = false;
        let mut has_interactable_gear = false;
        let mut gear_rx = 0.0f32;
        let mut gear_rz = 0.0f32;
        for h in 0..MAX_HAZARDS {
            let b = OFF_HAZARDS + h * HAZARD_FEAT_DIM;
            if obs[b] < 0.5 {
                continue;
            }
            let kind = obs[b + 1].round() as u8;
            let rx = obs[b + 2] * 25.0;
            let rz = obs[b + 3] * 25.0;
            let dist = obs[b + 4] * 25.0;
            let vx = obs[b + 5] * 30.0;
            let vz = obs[b + 6] * 30.0;
            let rad = obs[b + 7] * 10.0;
            let damaging = obs[b + 8] > 0.5;

            if kind == HazardKind::DroppedGear as u8 && obs[b + 10] > 0.5 {
                has_interactable_gear = true;
                gear_rx = rx;
                gear_rz = rz;
            }
            if !damaging {
                continue;
            }
            match kind {
                // Bishop target reticle or active lingering blast: get outside `rad + 1.5u` immediately!
                3 | 4 | 6 | 7 => {
                    let safe_r = rad + 1.8;
                    if dist < safe_r {
                        let d = dist.max(0.05);
                        dodge_x -= (rx / d) * 3.0;
                        dodge_z -= (rz / d) * 3.0;
                        urgent_dodge = true;
                    }
                }
                // Projectiles, Horn Pincers, Rook Charge Lane: step perpendicular to velocity!
                0 | 1 | 2 | 5 => {
                    let spd = vx.hypot(vz);
                    if spd > 1.0 && dist < 11.0 {
                        let ux = vx / spd;
                        let uz = vz / spd;
                        // Vector from hazard to Wilson is `(-rx, -rz)`
                        let along = (-rx) * ux + (-rz) * uz;
                        let perp = (-rx) * (-uz) + (-rz) * ux;
                        if along > -1.5 && along < 12.0 && perp.abs() < rad + 2.0 {
                            let sign = if perp >= 0.0 { 1.0 } else { -1.0 };
                            dodge_x += (-uz) * sign * 3.2;
                            dodge_z += ux * sign * 3.2;
                            urgent_dodge = true;
                        }
                    }
                }
                _ => {}
            }
        }

        // 3. Scan visible mobs (`mob_tokens[16][32]`)
        let mut active_mobs: [(usize, u8, f32, f32, f32, u8, f32, bool, bool, bool); MAX_MOBS] =
            [(0, 0, 0.0, 0.0, 99.0, 0, 0.0, false, false, false); MAX_MOBS];
        let mut mob_cnt = 0usize;
        let mut chasing_beefalo = 0usize;
        let mut beefalo_pos = [(0.0f32, 0.0f32); 4];
        let mut threatening_near = 0usize;
        let mut rook_charging_near = false;

        for slot in 0..MAX_MOBS {
            let b = OFF_MOBS + slot * MOB_FEAT_DIM;
            if obs[b] < 0.5 {
                continue;
            }
            let sp = obs[b + 1].round() as u8;
            let rx = obs[b + 2] * 25.0;
            let rz = obs[b + 3] * 25.0;
            let dist = obs[b + 4] * 25.0;
            let tgt_p = obs[b + 12] > 0.5;
            let hostile = obs[b + 13] > 0.5;
            let can_atk = obs[b + 14] > 0.5;
            let sleeping = obs[b + 29] > 0.5;
            let mut anim_id = 0u8;
            for a in 0..NUM_UNIFIED_ANIMS {
                if obs[b + 16 + a] > 0.5 {
                    anim_id = a as u8;
                    break;
                }
            }
            let st_el = obs[b + 26] * 4.0;
            if sp == SpeciesId::Beefalo as u8 && tgt_p && chasing_beefalo < 4 {
                beefalo_pos[chasing_beefalo] = (rx, rz);
                chasing_beefalo += 1;
            }
            if !sleeping && (tgt_p || hostile) && dist < 12.0 {
                threatening_near += 1;
            }
            if (sp == SpeciesId::Rook as u8 || sp == SpeciesId::RookNightmare as u8)
                && (anim_id == UnifiedAnim::Windup as u8 || anim_id == UnifiedAnim::AttackActive as u8)
                && dist < 14.0
            {
                rook_charging_near = true;
            }
            active_mobs[mob_cnt] = (slot, sp, rx, rz, dist, anim_id, st_el, tgt_p, can_atk, sleeping);
            mob_cnt += 1;
        }

        // 4. Darkness survival priority (never die to Charlie!)
        // In `EVADE_AND_ESCAPE`, prefer mobile hand light (`EQUIP_LANTERN`/`EQUIP_TORCH`) so Wilson keeps running!
        if needs_light && !in_light {
            if is_evade {
                if verb_mask[VerbAction::EquipLantern as usize] {
                    return PolicyAction::new(pick_safe_dir(flee_dx, flee_dz, true), VerbAction::EquipLantern);
                }
                if verb_mask[VerbAction::EquipTorch as usize] {
                    return PolicyAction::new(pick_safe_dir(flee_dx, flee_dz, true), VerbAction::EquipTorch);
                }
            }
            if verb_mask[VerbAction::DropLantern as usize] && !is_evade {
                return PolicyAction::new(0, VerbAction::DropLantern);
            }
            if verb_mask[VerbAction::EquipLantern as usize] {
                return PolicyAction::new(pick_safe_dir(dodge_x, dodge_z, true), VerbAction::EquipLantern);
            }
            if verb_mask[VerbAction::TossTorch as usize] {
                return PolicyAction::new(0, VerbAction::TossTorch);
            }
            if verb_mask[VerbAction::EatGlowberry as usize] {
                return PolicyAction::new(0, VerbAction::EatGlowberry);
            }
            if verb_mask[VerbAction::EquipTorch as usize] {
                return PolicyAction::new(pick_safe_dir(dodge_x, dodge_z, true), VerbAction::EquipTorch);
            }
            if verb_mask[VerbAction::CraftTorch as usize] {
                return PolicyAction::new(0, VerbAction::CraftTorch);
            }
        }
        // If holding lantern while fighting in darkness, drop it so we can equip weapon!
        if needs_light && obs[25] > 0.5 && verb_mask[VerbAction::DropLantern as usize] && !is_evade {
            return PolicyAction::new(0, VerbAction::DropLantern);
        }

        // 5. Re-equip armor if broken (`0t` instant alongside movement!)
        if verb_mask[VerbAction::EquipFootballhat as usize] && obs[30] <= 0.01 {
            return PolicyAction::new(pick_safe_dir(dodge_x, dodge_z, true), VerbAction::EquipFootballhat);
        }
        if verb_mask[VerbAction::EquipArmorwood as usize] && obs[31] <= 0.01 {
            return PolicyAction::new(pick_safe_dir(dodge_x, dodge_z, true), VerbAction::EquipArmorwood);
        }

        // 6. Urgent hazard dodge overrides offensive actions!
        if urgent_dodge {
            let dir = pick_safe_dir(dodge_x, dodge_z, true);
            return PolicyAction::new(dir, VerbAction::None);
        }

        // 7. Pan Flute crowd control (`>= 3` threats or overwhelming escape, when safe enough to finish F30!)
        let nearest_awake_dist = active_mobs[..mob_cnt]
            .iter()
            .filter(|m| !m.9)
            .map(|m| m.4)
            .fold(f32::INFINITY, f32::min);
        if verb_mask[VerbAction::PlayPanflute as usize]
            && ((is_evade && threatening_near >= 2 && nearest_awake_dist >= 4.0)
                || (threatening_near >= 3 && nearest_awake_dist >= 4.0))
        {
            return PolicyAction::new(0, VerbAction::PlayPanflute);
        }

        // 8. Emergency heal when HP low & safe
        if hp < 0.55 && verb_mask[VerbAction::EatHealQuick as usize] {
            let too_close = active_mobs[..mob_cnt]
                .iter()
                .any(|m| !m.9 && m.4 < 4.5 && (m.5 == UnifiedAnim::Windup as u8 || m.5 == UnifiedAnim::AttackActive as u8));
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealQuick);
            }
        }
        if hp < 0.42 && verb_mask[VerbAction::EatHealMeat as usize] {
            let too_close = active_mobs[..mob_cnt].iter().any(|m| !m.9 && m.4 < 6.0);
            if !too_close {
                return PolicyAction::new(0, VerbAction::EatHealMeat);
            }
        }

        // 9. `EVADE_AND_ESCAPE` mode: disengage cleanly along `flee_bearing` or away from threats!
        if is_evade {
            let mut fx = if has_flee { flee_dx * 2.0 } else { 0.0 };
            let mut fz = if has_flee { flee_dz * 2.0 } else { 0.0 };
            for &( _, _, rx, rz, dist, _, _, _, _, sleeping ) in &active_mobs[..mob_cnt] {
                if sleeping || dist > 16.0 {
                    continue;
                }
                let d = dist.max(0.2);
                let w = 1.5 / d;
                fx -= (rx / d) * w;
                fz -= (rz / d) * w;
            }
            if fx.hypot(fz) < 0.05 {
                fx = 1.0;
            }
            return PolicyAction::new(pick_safe_dir(fx, fz, true), VerbAction::None);
        }

        // 10. Re-equip best melee weapon if unarmed / lantern / torch (never poke slurtles with torch!)
        if hands_unarmed_or_lantern || hands_torch {
            for &v in &[
                VerbAction::EquipHambat,
                VerbAction::EquipSpear,
                VerbAction::EquipAxe,
                VerbAction::EquipPickaxe,
            ] {
                if verb_mask[v as usize] {
                    return PolicyAction::new(0, v);
                }
            }
        }

        // 11. Recover dropped gear if close and not threatened
        if has_interactable_gear && verb_mask[VerbAction::PickupGroundGear as usize] {
            let threat_imminent = active_mobs[..mob_cnt]
                .iter()
                .any(|m| !m.9 && m.4 < 4.0 && (m.5 == UnifiedAnim::Windup as u8 || m.5 == UnifiedAnim::AttackActive as u8));
            if !threat_imminent {
                let _ = (gear_rx, gear_rz);
                return PolicyAction::new(0, VerbAction::PickupGroundGear);
            }
        }

        // 12. Beefalo herd split: if 2+ beefalo both pursue Wilson, kite away until one drops pursuit!
        if chasing_beefalo >= 2 {
            let cx = (beefalo_pos[0].0 + beefalo_pos[1].0) * 0.5;
            let cz = (beefalo_pos[0].1 + beefalo_pos[1].1) * 0.5;
            let dir = pick_safe_dir(-cx, -cz, true);
            return PolicyAction::new(dir, VerbAction::None);
        }

        // 13. Select primary target slot (prefer legal attackable awake mob; avoid sleeping/shelled if others awake)
        let mut chosen_idx: Option<usize> = None;
        for i in 0..mob_cnt {
            let (slot, _sp, _rx, _rz, _d, anim, _el, _tp, can_atk, sleeping) = active_mobs[i];
            if !can_atk || !verb_mask[UTILITY_VERBS + slot] {
                continue;
            }
            if !sleeping && anim != UnifiedAnim::ShellHide as u8 {
                chosen_idx = Some(i);
                break;
            }
        }
        if chosen_idx.is_none() {
            for i in 0..mob_cnt {
                let (slot, _sp, _rx, _rz, _d, anim, _el, _tp, can_atk, _sleeping) = active_mobs[i];
                if can_atk && verb_mask[UTILITY_VERBS + slot] && anim != UnifiedAnim::ShellHide as u8 {
                    chosen_idx = Some(i);
                    break;
                }
            }
        }

        // Check if ANY nearby awake mob is winding up / actively striking -> step back / sidestep!
        for i in 0..mob_cnt {
            let (_slot, sp, rx, rz, dist, anim, st_el, _tp, _ca, sleeping) = active_mobs[i];
            if sleeping {
                continue;
            }
            // Stunlockable species (`spider`, `bee`, `killerbee`) don't need dodging if 1v1!
            let stunlockable = (sp == SpeciesId::Spider as u8
                || sp == SpeciesId::Bee as u8
                || sp == SpeciesId::Killerbee as u8)
                && threatening_near <= 1;
            if stunlockable {
                continue;
            }
            // Operator Rook Rule: back off if rook charging with another enemy
            if rook_charging_near && threatening_near >= 2 {
                let d = dist.max(0.2);
                return PolicyAction::new(pick_safe_dir(-rx / d, -rz / d, true), VerbAction::None);
            }
            let in_danger_windup = anim == UnifiedAnim::Windup as u8
                || (anim == UnifiedAnim::AttackActive as u8 && {
                    // Exact local elapsed time inside `AttackActive` before impact frame!
                    // (Species with separate `Windup` reset `state_elapsed` on entry to `AttackActive`.)
                    let impact_s = match SpeciesId::from_u8(sp) {
                        SpeciesId::Worm => 0.85,
                        SpeciesId::Slurper => 1.02,
                        SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 0.65,
                        SpeciesId::Spider | SpeciesId::SpiderHider | SpeciesId::SpiderSpitter => 0.84,
                        SpeciesId::MonkeyNormal | SpeciesId::MonkeyNightmare => 0.58,
                        SpeciesId::Knight | SpeciesId::KnightNightmare => 0.48,
                        SpeciesId::Bunnyman | SpeciesId::BunnymanBeardlord | SpeciesId::Pigman | SpeciesId::Merm => 0.45,
                        SpeciesId::Slurtle => 0.32,
                        SpeciesId::Bat => 0.35,
                        // Windup->Attack species (local impact ticks inside `AttackActive`):
                        SpeciesId::Beefalo | SpeciesId::Terrorbeak | SpeciesId::Nightmarebeak | SpeciesId::RuinsNightmare => 0.35,
                        SpeciesId::Frog | SpeciesId::CrawlingHorror | SpeciesId::CrawlingNightmare => 0.28,
                        SpeciesId::Tallbird | SpeciesId::Hound | SpeciesId::Firehound | SpeciesId::Icehound => 0.08,
                        SpeciesId::Werepig | SpeciesId::Frankenpig => 0.05,
                        _ => 0.45,
                    };
                    st_el < impact_s
                });
            let danger_r = match SpeciesId::from_u8(sp) {
                SpeciesId::RuinsNightmare => 4.6,
                SpeciesId::SpiderWarrior | SpeciesId::SpiderDropper => 6.8,
                SpeciesId::Slurper => 7.5,
                _ => 4.2,
            };
            if in_danger_windup && dist < danger_r {
                let d = dist.max(0.1);
                // Side-step perpendicular for lungers (`spider_warrior`, `frankenpig`, `werepig`, `slurper`, `rook`),
                // step radially out for stationary bites!
                let (wx, wz) = if matches!(
                    SpeciesId::from_u8(sp),
                    SpeciesId::SpiderWarrior
                        | SpeciesId::SpiderDropper
                        | SpeciesId::Werepig
                        | SpeciesId::Frankenpig
                        | SpeciesId::Slurper
                        | SpeciesId::Rook
                        | SpeciesId::RookNightmare
                ) {
                    (-rz / d - rx / d * 0.4, rx / d - rz / d * 0.4)
                } else {
                    (-rx / d, -rz / d)
                };
                return PolicyAction::new(pick_safe_dir(wx, wz, true), VerbAction::None);
            }
        }

        // If target is burrowed (`worm`) or `ShellHide` (`spider_hider`, `slurtle`), hover at safe bait distance (`~3.3u` for worm, `~4.5u` for shell)!
        if let Some(i) = chosen_idx {
            let (slot, _sp, rx, rz, dist, _anim, _el, _tp, _ca, _sl) = active_mobs[i];
            if dist <= 3.0 {
                return PolicyAction::new(0, VerbAction::attack_slot(slot));
            }
            // Close in if out of melee range (or use attack pursuit directly!)
            if dist <= 16.0 {
                return PolicyAction::new(pick_safe_dir(rx, rz, true), VerbAction::attack_slot(slot));
            }
            return PolicyAction::new(pick_safe_dir(rx, rz, true), VerbAction::None);
        }

        // No immediately attackable mob (e.g., worm burrowed, mole underground, slurtle/hider shelled):
        // Approach burrowed worm to bait emerge (`<= 3.2u`), wait at safe distance from shelled mobs!
        if mob_cnt > 0 {
            let (_slot, sp, rx, rz, dist, anim, _el, _tp, _ca, _sl) = active_mobs[0];
            if sp == SpeciesId::Worm as u8 && anim == UnifiedAnim::BurrowOrTeleport as u8 {
                if dist > 2.8 {
                    return PolicyAction::new(pick_safe_dir(rx, rz, true), VerbAction::None);
                }
                return PolicyAction::HOLD;
            }
            if anim == UnifiedAnim::ShellHide as u8 {
                if dist < 4.5 {
                    return PolicyAction::new(pick_safe_dir(-rx, -rz, true), VerbAction::None);
                }
                return PolicyAction::HOLD;
            }
            if dist > 2.5 {
                return PolicyAction::new(pick_safe_dir(rx, rz, true), VerbAction::None);
            }
        }

        PolicyAction::HOLD
    }
}
