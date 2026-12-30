use dst_anim::AnimState;
use dst_core::{Guid, GuidGenerator, TagSet, Vec3};
use dst_physics::BodyHandle;
use rustc_hash::FxHashMap;

/// Facing mode configured via `Transform:SetNoFaced/TwoFaced/FourFaced/SixFaced/EightFaced`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransformFacingModel {
    #[default]
    NoFaced,
    TwoFaced,
    FourFaced,
    SixFaced,
    EightFaced,
}

/// Authoritative Rust-side native record for one DST `Entity`.
#[derive(Clone, Debug)]
pub struct EntityRecord {
    pub guid: Guid,
    pub prefab: String,
    pub name: String,
    pub valid: bool,
    pub awake: bool,
    pub can_sleep: bool,
    pub sleep_state_pending: bool,
    pub visible: bool,
    pub in_limbo: bool,
    pub pristine: bool,
    pub clickable: bool,
    pub selected: bool,
    pub can_predict_movement: bool,
    pub is_predicting_movement: bool,
    pub tags: TagSet,
    pub parent: Option<Guid>,
    pub children: Vec<Guid>,
    pub platform: Option<Guid>,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,

    // Transform component
    pub has_transform: bool,
    pub local_pos: Vec3,
    pub rotation_deg: f32,
    pub scale: Vec3,
    pub facing_model: TransformFacingModel,
    pub is_on_platform: bool,

    // Network component
    pub has_network: bool,
    pub network_id: u32,
    pub user_id: String,
    pub client_name: String,
    pub player_age: f64,
    pub user_flags: u32,
    pub classified_target: Option<Guid>,
    pub player_colour: [f32; 4],

    // Attached native component state & handles
    pub anim_state: Option<AnimState>,
    /// Raw Lua byte strings for lossless `SetBuild`/`GetBuild` & `SetSkin`/`GetSkinBuild` round-trips (`F-075`).
    pub anim_build_raw: Vec<u8>,
    pub anim_skin_raw: Vec<u8>,
    pub physics_body: Option<BodyHandle>,
    pub has_light: bool,
    pub has_light_watcher: bool,
    pub has_sound_emitter: bool,
    pub has_follower: bool,
    pub has_minimap_entity: bool,
    pub has_dynamic_shadow: bool,
    pub has_ground_creep_entity: bool,
    pub has_map_explorer: bool,

    // Follower metadata
    pub follower_target: Option<Guid>,
    pub follower_symbol: String,
    pub follower_offset: Vec3,

    // MiniMapEntity metadata
    pub minimap_icon: String,
    pub minimap_priority: i32,
    pub minimap_enabled: bool,
    pub minimap_draw_over_fog: bool,
    pub minimap_always_outside_vrs: bool,
    pub minimap_can_use_cache: bool,
    pub minimap_restriction: String,
}

impl EntityRecord {
    pub fn new(guid: Guid) -> Self {
        Self {
            guid,
            prefab: String::new(),
            name: String::new(),
            valid: true,
            awake: true,
            can_sleep: true,
            sleep_state_pending: true,
            visible: true,
            in_limbo: false,
            pristine: false,
            clickable: true,
            selected: false,
            can_predict_movement: false,
            is_predicting_movement: false,
            tags: TagSet::new(),
            parent: None,
            children: Vec::new(),
            platform: None,
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            has_transform: false,
            local_pos: Vec3::ZERO,
            rotation_deg: 0.0,
            scale: Vec3::new(1.0, 1.0, 1.0),
            facing_model: TransformFacingModel::NoFaced,
            is_on_platform: false,
            has_network: false,
            network_id: guid.0,
            user_id: String::new(),
            client_name: String::new(),
            player_age: 0.0,
            user_flags: 0,
            classified_target: None,
            player_colour: [1.0, 1.0, 1.0, 1.0],
            anim_state: None,
            anim_build_raw: Vec::new(),
            anim_skin_raw: Vec::new(),
            physics_body: None,
            has_light: false,
            has_light_watcher: false,
            has_sound_emitter: false,
            has_follower: false,
            has_minimap_entity: false,
            has_dynamic_shadow: false,
            has_ground_creep_entity: false,
            has_map_explorer: false,
            follower_target: None,
            follower_symbol: String::new(),
            follower_offset: Vec3::ZERO,
            minimap_icon: String::new(),
            minimap_priority: 0,
            minimap_enabled: true,
            minimap_draw_over_fog: false,
            minimap_always_outside_vrs: false,
            minimap_can_use_cache: true,
            minimap_restriction: String::new(),
        }
    }
}

/// Dense authoritative store of native DST entities indexed by monotonic [`Guid`].
#[derive(Debug, Default)]
pub struct EntityStore {
    guids: GuidGenerator,
    records: FxHashMap<Guid, EntityRecord>,
    active_count: usize,
}

impl EntityStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create(&mut self) -> Guid {
        let guid = self.guids.alloc();
        self.records.insert(guid, EntityRecord::new(guid));
        self.active_count += 1;
        guid
    }

    /// Marks `guid` retired (`valid = false`), detaches parent/children, and decrements live count.
    /// Returns `true` if the entity was previously valid.
    pub fn retire(&mut self, guid: Guid) -> bool {
        let Some(rec) = self.records.get_mut(&guid) else {
            return false;
        };
        if !rec.valid {
            return false;
        }
        rec.valid = false;
        let old_parent = rec.parent.take();
        let old_children = std::mem::take(&mut rec.children);
        self.active_count = self.active_count.saturating_sub(1);

        if let Some(p) = old_parent {
            if let Some(prec) = self.records.get_mut(&p) {
                prec.children.retain(|&c| c != guid);
            }
        }
        for c in old_children {
            if let Some(crec) = self.records.get_mut(&c) {
                if crec.parent == Some(guid) {
                    crec.parent = None;
                }
            }
        }
        true
    }

    #[inline]
    pub fn get(&self, guid: Guid) -> Option<&EntityRecord> {
        self.records.get(&guid)
    }

    #[inline]
    pub fn get_mut(&mut self, guid: Guid) -> Option<&mut EntityRecord> {
        self.records.get_mut(&guid)
    }

    #[inline]
    pub fn is_valid(&self, guid: Guid) -> bool {
        self.records.get(&guid).is_some_and(|r| r.valid)
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Discard tombstones at an episode boundary. GUIDs remain monotonic so
    /// a stale Lua proxy or delayed RPC can never refer to a later entity.
    pub fn purge_retired(&mut self) {
        self.records.retain(|_, record| record.valid);
    }

    pub fn iter_valid(&self) -> impl Iterator<Item = &EntityRecord> {
        self.records.values().filter(|r| r.valid)
    }

    /// Sets `child`'s parent entity while maintaining bidirectional `children` lists.
    pub fn set_parent(&mut self, child: Guid, new_parent: Option<Guid>) {
        if new_parent == Some(child) {
            return;
        }
        let old_parent = self.records.get(&child).and_then(|r| r.parent);
        if old_parent == new_parent {
            return;
        }
        if let Some(op) = old_parent {
            if let Some(prec) = self.records.get_mut(&op) {
                prec.children.retain(|&c| c != child);
            }
        }
        if let Some(crec) = self.records.get_mut(&child) {
            crec.parent = new_parent;
        }
        if let Some(np) = new_parent {
            if let Some(prec) = self.records.get_mut(&np) {
                if !prec.children.contains(&child) {
                    prec.children.push(child);
                }
            }
        }
    }

    /// Updates local position of `guid`.
    pub fn set_local_position(&mut self, guid: Guid, pos: Vec3) {
        if let Some(rec) = self.records.get_mut(&guid) {
            rec.local_pos = pos;
        }
    }

    /// Computes authoritative world position by walking the parent chain (`parent_world + local`,
    /// live-verified `#17` §4 parenting semantics).
    pub fn world_position(&self, guid: Guid) -> Vec3 {
        let mut pos = Vec3::ZERO;
        let mut cur = Some(guid);
        let mut depth = 0u8;
        while let Some(g) = cur {
            if depth >= 16 {
                break;
            }
            let Some(rec) = self.records.get(&g) else {
                break;
            };
            pos += rec.local_pos;
            cur = rec.parent;
            depth += 1;
        }
        pos
    }

    /// Transforms a point in `guid`'s local frame into world coordinates.
    pub fn local_to_world_space(&self, guid: Guid, local: Vec3) -> Vec3 {
        let origin = self.world_position(guid);
        let yaw_rad = self
            .records
            .get(&guid)
            .map(|r| r.rotation_deg.to_radians())
            .unwrap_or(0.0);
        origin + local.local_to_world_vel(yaw_rad)
    }

    /// Transforms a world-space point into `guid`'s local frame.
    pub fn world_to_local_space(&self, guid: Guid, world: Vec3) -> Vec3 {
        let origin = self.world_position(guid);
        let yaw_rad = self
            .records
            .get(&guid)
            .map(|r| r.rotation_deg.to_radians())
            .unwrap_or(0.0);
        (world - origin).world_to_local_vel(yaw_rad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episode_purge_bounds_storage_without_recycling_guids() {
        let mut store = EntityStore::new();
        let world = store.create();
        let mut previous = world;
        for _ in 0..500 {
            let player = store.create();
            assert!(player.0 > previous.0);
            assert!(store.retire(player));
            store.purge_retired();
            assert!(store.get(player).is_none());
            assert!(store.is_valid(world));
            assert_eq!(store.active_count(), 1);
            assert_eq!(store.records.len(), 1);
            previous = player;
        }
    }
}
