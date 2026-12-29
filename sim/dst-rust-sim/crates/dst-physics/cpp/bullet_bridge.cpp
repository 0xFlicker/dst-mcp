// Clean-room C-ABI bridge over vendored Bullet3 core (LinearMath + BulletCollision + BulletDynamics).
// Implements exact DST build-768999 calibrated dynamics:
// - Fixed 1/60s substeps, gravity = -40.0 u/s^2, ground Y=0 (restitution=0.5, friction=1.0)
// - Deterministic solver (SOLVER_RANDOMIZE_ORDER & SOLVER_USE_WARMSTARTING cleared)
// - Ground-aligned vertical shape offsets (Capsule: r+h/2, Cylinder: h/2, Sphere: r, TriMesh: 0)
// - Klei local-to-world motor/override + additive external world velocity
// - Unmodified Bullet [0, 1] linear damping clamping
// - Symmetric 32-bit COLLISION group/mask filtering + local mask override + collides flag
// - Pre-impact velocity capture on lifetime_in_frames == 1 contact callbacks

#include <btBulletDynamicsCommon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t COLLISION_GROUND = 32;
constexpr int32_t ALL_MASK = 0x7FFFFFFF;

enum class ShapeKind : uint8_t {
    None = 0,
    Capsule = 1,
    Cylinder = 2,
    Sphere = 3,
    TriangleMesh = 4,
};

struct CContactEvent {
    uint32_t guid_a;
    uint32_t guid_b;
    float pos_a[3];
    float pos_b[3];
    float normal_b[3];
    int32_t lifetime_in_frames;
    float pre_vel_a[3];
    float pre_vel_b[3];
};

struct CCalibration {
    float gravity_y;
    uint32_t substeps_per_tick;
    float ground_restitution;
    float ground_friction;
    float collision_margin;
};

struct CTileWallSegment {
    float ax;
    float az;
    float bx;
    float bz;
    float height;
};

struct BodyRecord {
    uint32_t handle = 0;
    uint32_t guid = 0;
    bool alive = false;
    bool in_world = false;

    ShapeKind shape_kind = ShapeKind::None;
    float radius = 0.0f;
    float height = 0.0f;
    float y_offset = 0.0f;
    std::unique_ptr<btTriangleMesh> tri_mesh;
    std::unique_ptr<btCollisionShape> shape;
    std::unique_ptr<btDefaultMotionState> motion_state;
    std::unique_ptr<btRigidBody> body;

    float mass = 0.0f;
    bool temp_mass0 = false;
    float friction = 0.0f;
    float damping = 0.0f;
    float restitution = 0.0f;

    uint32_t group = 0;
    uint32_t mask = 0;
    bool has_local_mask = false;
    uint32_t local_mask = 0;
    bool collides = true;
    bool active = true;
    bool dont_remove_on_sleep = false;
    bool has_callback = false;
    bool disable_sleep_deactivation = false;

    float yaw_rad = 0.0f;
    btVector3 entity_pos = btVector3(0, 0, 0);

    bool motor_active = false;
    btVector3 motor_local = btVector3(0, 0, 0);
    bool motor_override_active = false;
    btVector3 motor_override_local = btVector3(0, 0, 0);
    btVector3 motor_external = btVector3(0, 0, 0);
    btVector3 pre_step_vel = btVector3(0, 0, 0);

    bool has_constrain = false;
    uint32_t constrain_target = 0;

    bool has_p2p = false;
    uint32_t p2p_target = 0;
    btVector3 p2p_pivot_a = btVector3(0, 0, 0);
    btVector3 p2p_pivot_b = btVector3(0, 0, 0);
    std::unique_ptr<btPoint2PointConstraint> p2p_constraint;

    uint32_t effective_mask() const {
        return has_local_mask ? local_mask : mask;
    }

    float effective_mass() const {
        return temp_mass0 ? 0.0f : mass;
    }

    btVector3 local_to_world_vel(const btVector3& lv) const {
        const float s = std::sin(yaw_rad);
        const float c = std::cos(yaw_rad);
        return btVector3(
            lv.x() * c + lv.z() * s,
            lv.y(),
            -lv.x() * s + lv.z() * c
        );
    }
};

struct TileWallLayer {
    uint32_t world_guid = 0;
    uint32_t collision_group = 0;
    std::unique_ptr<btTriangleMesh> mesh;
    std::unique_ptr<btBvhTriangleMeshShape> shape;
    std::unique_ptr<btDefaultMotionState> motion_state;
    std::unique_ptr<btRigidBody> body;
    BodyRecord tag_record; // lightweight userPointer holder for world_guid
};

struct DstOverlapFilterCallback : public btOverlapFilterCallback {
    bool needBroadphaseCollision(btBroadphaseProxy* proxy0, btBroadphaseProxy* proxy1) const override {
        const bool mask_ok =
            ((proxy0->m_collisionFilterGroup & proxy1->m_collisionFilterMask) != 0) &&
            ((proxy1->m_collisionFilterGroup & proxy0->m_collisionFilterMask) != 0);
        if (!mask_ok) {
            return false;
        }
        auto* co0 = static_cast<btCollisionObject*>(proxy0->m_clientObject);
        auto* co1 = static_cast<btCollisionObject*>(proxy1->m_clientObject);
        auto* r0 = static_cast<BodyRecord*>(co0->getUserPointer());
        auto* r1 = static_cast<BodyRecord*>(co1->getUserPointer());
        if (r0 && !r0->collides) return false;
        if (r1 && !r1->collides) return false;
        return true;
    }
};

struct DstBulletWorld {
    CCalibration cal;
    std::unique_ptr<btDefaultCollisionConfiguration> config;
    std::unique_ptr<btCollisionDispatcher> dispatcher;
    std::unique_ptr<btDbvtBroadphase> broadphase;
    std::unique_ptr<btSequentialImpulseConstraintSolver> solver;
    std::unique_ptr<DstOverlapFilterCallback> filter_cb;
    std::unique_ptr<btDiscreteDynamicsWorld> world;

    // Ground plane Y=0
    std::unique_ptr<btStaticPlaneShape> ground_shape;
    std::unique_ptr<btDefaultMotionState> ground_ms;
    std::unique_ptr<btRigidBody> ground_body;

    // Bodies indexed by handle (1-based; slot 0 unused)
    std::vector<std::unique_ptr<BodyRecord>> bodies;
    std::vector<uint32_t> free_handles;

    // Static world tile walls keyed by collision_group
    std::unordered_map<uint32_t, std::unique_ptr<TileWallLayer>> wall_layers;

    // Contact output & reusable per-substep scratch buffers (zero heap allocs per substep)
    std::vector<CContactEvent> step_contacts;
    std::vector<CContactEvent> sub_events_scratch;
    std::vector<std::pair<uint64_t, int32_t>> pair_life_prev;
    std::vector<std::pair<uint64_t, int32_t>> pair_life_curr;

    DstBulletWorld(const CCalibration& c) : cal(c) {
        // Right-sized pools (~0.7 MiB instead of 5.7 MiB per world); Bullet gracefully
        // falls back to btAlignedAlloc if a world ever exceeds 512 simultaneous manifolds.
        btDefaultCollisionConstructionInfo ci;
        ci.m_defaultMaxPersistentManifoldPoolSize = 512;
        ci.m_defaultMaxCollisionAlgorithmPoolSize = 512;
        config = std::make_unique<btDefaultCollisionConfiguration>(ci);
        dispatcher = std::make_unique<btCollisionDispatcher>(config.get());
        broadphase = std::make_unique<btDbvtBroadphase>();
        solver = std::make_unique<btSequentialImpulseConstraintSolver>();
        filter_cb = std::make_unique<DstOverlapFilterCallback>();
        broadphase->getOverlappingPairCache()->setOverlapFilterCallback(filter_cb.get());

        world = std::make_unique<btDiscreteDynamicsWorld>(
            dispatcher.get(), broadphase.get(), solver.get(), config.get()
        );
        world->setGravity(btVector3(0.0f, cal.gravity_y, 0.0f));
        auto& info = world->getSolverInfo();
        info.m_solverMode &= ~SOLVER_RANDMIZE_ORDER;
        info.m_solverMode &= ~SOLVER_USE_WARMSTARTING;
        info.m_splitImpulse = 0; // keeps gNumSplitImpulseRecoveries global untouched
        info.m_numIterations = 10;

        step_contacts.reserve(32);
        sub_events_scratch.reserve(32);
        pair_life_prev.reserve(32);
        pair_life_curr.reserve(32);

        // Ground plane at Y = 0
        ground_shape = std::make_unique<btStaticPlaneShape>(btVector3(0.0f, 1.0f, 0.0f), 0.0f);
        btTransform gtr;
        gtr.setIdentity();
        ground_ms = std::make_unique<btDefaultMotionState>(gtr);
        btRigidBody::btRigidBodyConstructionInfo ginfo(0.0f, ground_ms.get(), ground_shape.get());
        ginfo.m_restitution = cal.ground_restitution;
        ginfo.m_friction = cal.ground_friction;
        ground_body = std::make_unique<btRigidBody>(ginfo);
        ground_body->setUserPointer(nullptr);
        world->addRigidBody(ground_body.get(), static_cast<int>(COLLISION_GROUND), ALL_MASK);

        world->setInternalTickCallback(pre_tick_cb, this, true);
        world->setInternalTickCallback(post_tick_cb, this, false);

        bodies.emplace_back(nullptr); // handle 0 reserved
    }

    ~DstBulletWorld() {
        // Remove constraints before bodies, then bodies before world
        for (auto& rec : bodies) {
            if (rec && rec->p2p_constraint) {
                world->removeConstraint(rec->p2p_constraint.get());
                rec->p2p_constraint.reset();
            }
        }
        for (auto& rec : bodies) {
            if (rec && rec->body && rec->in_world) {
                world->removeRigidBody(rec->body.get());
                rec->in_world = false;
            }
        }
        for (auto& kv : wall_layers) {
            if (kv.second && kv.second->body) {
                world->removeRigidBody(kv.second->body.get());
            }
        }
        if (ground_body) {
            world->removeRigidBody(ground_body.get());
        }
    }

    BodyRecord* get_body(uint32_t h) {
        if (h == 0 || h >= bodies.size()) return nullptr;
        BodyRecord* rec = bodies[h].get();
        return (rec && rec->alive) ? rec : nullptr;
    }

    void detach_p2p(BodyRecord* rec) {
        if (rec->p2p_constraint) {
            world->removeConstraint(rec->p2p_constraint.get());
            rec->p2p_constraint.reset();
        }
    }

    void rebuild_p2p(BodyRecord* rec) {
        detach_p2p(rec);
        if (!rec->has_p2p || !rec->body || !rec->in_world) return;
        BodyRecord* target = get_body(rec->p2p_target);
        if (!target || !target->body || !target->in_world) return;
        btVector3 pa(rec->p2p_pivot_a.x(), rec->p2p_pivot_a.y() - rec->y_offset, rec->p2p_pivot_a.z());
        btVector3 pb(rec->p2p_pivot_b.x(), rec->p2p_pivot_b.y() - target->y_offset, rec->p2p_pivot_b.z());
        rec->p2p_constraint = std::make_unique<btPoint2PointConstraint>(*rec->body, *target->body, pa, pb);
        world->addConstraint(rec->p2p_constraint.get(), true);
    }

    void remove_from_world(BodyRecord* rec) {
        // Also detach any P2P constraints referencing this body
        for (auto& other : bodies) {
            if (other && other->alive && other->has_p2p && other->p2p_target == rec->handle) {
                detach_p2p(other.get());
            }
        }
        detach_p2p(rec);
        if (rec->body && rec->in_world) {
            world->removeRigidBody(rec->body.get());
            rec->in_world = false;
        }
    }

    void sync_body_in_world(BodyRecord* rec) {
        if (!rec->body) return;
        const bool should_be_in = rec->active && rec->shape != nullptr;
        if (rec->in_world) {
            remove_from_world(rec);
        }
        if (should_be_in) {
            const float eff_m = rec->effective_mass();
            rec->body->setMassProps(eff_m, btVector3(0, 0, 0));
            rec->body->updateInertiaTensor();
            rec->body->setAngularFactor(btVector3(0.0f, 0.0f, 0.0f));
            rec->body->setFriction(rec->friction);
            rec->body->setRestitution(rec->restitution);
            // Bullet clamps linear damping to [0, 1] identically to live DST (#17 §5.2).
            rec->body->setDamping(rec->damping, 0.0f);
            if (eff_m == 0.0f) {
                rec->body->setCollisionFlags(rec->body->getCollisionFlags() | btCollisionObject::CF_STATIC_OBJECT);
                rec->body->setLinearVelocity(btVector3(0, 0, 0));
            } else {
                rec->body->setCollisionFlags(rec->body->getCollisionFlags() & ~btCollisionObject::CF_STATIC_OBJECT);
            }
            if (rec->disable_sleep_deactivation) {
                rec->body->setActivationState(DISABLE_DEACTIVATION);
            } else {
                rec->body->forceActivationState(ACTIVE_TAG);
            }
            const int g = static_cast<int>(rec->group);
            const int m = static_cast<int>(rec->effective_mask());
            world->addRigidBody(rec->body.get(), g, m);
            rec->in_world = true;
            rebuild_p2p(rec);
            for (auto& other : bodies) {
                if (other && other->alive && other->has_p2p && other->p2p_target == rec->handle) {
                    rebuild_p2p(other.get());
                }
            }
        }
    }

    void rebuild_rigid_body(BodyRecord* rec) {
        btVector3 saved_vel(0, 0, 0);
        if (rec->body) {
            saved_vel = rec->body->getLinearVelocity();
        }
        remove_from_world(rec);
        rec->body.reset();
        rec->motion_state.reset();
        if (!rec->shape) return;

        btTransform tr;
        tr.setIdentity();
        tr.setOrigin(btVector3(rec->entity_pos.x(), rec->entity_pos.y() + rec->y_offset, rec->entity_pos.z()));
        rec->motion_state = std::make_unique<btDefaultMotionState>(tr);
        const float eff_m = rec->effective_mass();
        btRigidBody::btRigidBodyConstructionInfo info(eff_m, rec->motion_state.get(), rec->shape.get(), btVector3(0, 0, 0));
        info.m_friction = rec->friction;
        info.m_restitution = rec->restitution;
        info.m_linearDamping = rec->damping;
        info.m_angularDamping = 0.0f;
        rec->body = std::make_unique<btRigidBody>(info);
        rec->body->setUserPointer(rec);
        rec->body->setAngularFactor(btVector3(0.0f, 0.0f, 0.0f));
        if (eff_m > 0.0f) {
            rec->body->setLinearVelocity(saved_vel);
        }
        sync_body_in_world(rec);
    }

    void prepare_substep_gravity(float sub_dt) {
        for (auto& urec : bodies) {
            if (!urec || !urec->alive || !urec->in_world || !urec->body) continue;
            BodyRecord* rec = urec.get();
            if (rec->effective_mass() <= 0.0f) continue;
            const bool has_ext = (rec->motor_external.length2() > 0.0f);
            if (rec->motor_override_active) {
                rec->body->setDamping(0.0f, 0.0f);
                const bool lock_y = (rec->motor_override_local.y() != 0.0f || rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f);
                rec->body->setGravity(btVector3(0.0f, lock_y ? 0.0f : cal.gravity_y, 0.0f));
            } else if (rec->motor_active) {
                rec->body->setDamping(0.0f, 0.0f);
                const bool lock_y = (rec->motor_local.y() != 0.0f || rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f);
                rec->body->setGravity(btVector3(0.0f, lock_y ? 0.0f : cal.gravity_y, 0.0f));
            } else if (has_ext) {
                rec->body->setDamping(0.0f, 0.0f);
                const bool lock_y = (rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f);
                rec->body->setGravity(btVector3(0.0f, lock_y ? 0.0f : cal.gravity_y, 0.0f));
            } else {
                // Match Bullet 2.82 (Live DST build 768999): v' = (v + g*dt) * (1 - clamp(d,0,1))^dt.
                // Bullet 3.25 applies damping before solver gravity impulse (v*f + g*dt), so
                // scaling gravity by f yields exact Bullet 2.82 equivalence while keeping
                // rest-contact restitution threshold intact.
                rec->body->setDamping(rec->damping, 0.0f);
                const float d_clamped = std::clamp(rec->damping, 0.0f, 1.0f);
                const float f = (d_clamped >= 1.0f)
                                    ? 0.0f
                                    : (d_clamped > 0.0f ? std::pow(1.0f - d_clamped, sub_dt) : 1.0f);
                rec->body->setGravity(btVector3(0.0f, cal.gravity_y * f, 0.0f));
            }
        }
    }

    static void pre_tick_cb(btDynamicsWorld* w, btScalar /*timeStep*/) {
        auto* self = static_cast<DstBulletWorld*>(w->getWorldUserInfo());
        // 1. Apply motor / override / external velocities & capture pre-impact velocity
        for (auto& urec : self->bodies) {
            if (!urec || !urec->alive || !urec->in_world || !urec->body) continue;
            BodyRecord* rec = urec.get();
            if (rec->effective_mass() <= 0.0f) {
                rec->pre_step_vel = btVector3(0, 0, 0);
                continue;
            }
            const bool has_ext = (rec->motor_external.length2() > 0.0f);
            if (rec->motor_override_active) {
                // Disable Bullet linear damping while motor drives velocity so damping>=1
                // does not zero motor velocity inside predictUnconstraintMotion().
                rec->body->setDamping(0.0f, 0.0f);
                btVector3 vw = rec->local_to_world_vel(rec->motor_override_local) + rec->motor_external;
                btVector3 cur = rec->body->getLinearVelocity();
                const float vy = (rec->motor_override_local.y() != 0.0f || rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f)
                                     ? vw.y()
                                     : cur.y();
                rec->body->setLinearVelocity(btVector3(vw.x(), vy, vw.z()));
                rec->body->activate(true);
            } else if (rec->motor_active) {
                rec->body->setDamping(0.0f, 0.0f);
                btVector3 vw = rec->local_to_world_vel(rec->motor_local) + rec->motor_external;
                btVector3 cur = rec->body->getLinearVelocity();
                const float vy = (rec->motor_local.y() != 0.0f || rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f)
                                     ? vw.y()
                                     : cur.y();
                rec->body->setLinearVelocity(btVector3(vw.x(), vy, vw.z()));
                rec->body->activate(true);
            } else if (has_ext) {
                rec->body->setDamping(0.0f, 0.0f);
                btVector3 cur = rec->body->getLinearVelocity();
                const float vy = (rec->motor_external.y() != 0.0f || rec->entity_pos.y() <= 0.001f)
                                     ? rec->motor_external.y()
                                     : cur.y();
                rec->body->setLinearVelocity(btVector3(rec->motor_external.x(), vy, rec->motor_external.z()));
                rec->body->activate(true);
            } else {
                // Free dynamics: restore configured linear damping (unmodified Bullet [0,1] clamp!)
                rec->body->setDamping(rec->damping, 0.0f);
            }
            rec->pre_step_vel = rec->body->getLinearVelocity();
        }
        // 2. Apply ConstrainTo rigid follow locks
        for (auto& urec : self->bodies) {
            if (!urec || !urec->alive || !urec->in_world || !urec->body || !urec->has_constrain) continue;
            BodyRecord* target = self->get_body(urec->constrain_target);
            if (!target || !target->body) continue;
            btTransform ttr = target->body->getWorldTransform();
            btVector3 tpos = ttr.getOrigin();
            const float ty = tpos.y() - target->y_offset;
            btTransform ctr;
            ctr.setIdentity();
            ctr.setOrigin(btVector3(tpos.x(), ty + urec->y_offset, tpos.z()));
            urec->body->setWorldTransform(ctr);
            if (urec->motion_state) urec->motion_state->setWorldTransform(ctr);
            urec->entity_pos = btVector3(tpos.x(), ty, tpos.z());
        }
    }

    static void post_tick_cb(btDynamicsWorld* w, btScalar /*timeStep*/) {
        auto* self = static_cast<DstBulletWorld*>(w->getWorldUserInfo());
        // Sync entity_pos from Bullet world transforms
        for (auto& urec : self->bodies) {
            if (!urec || !urec->alive || !urec->in_world || !urec->body) continue;
            btVector3 o = urec->body->getWorldTransform().getOrigin();
            urec->entity_pos = btVector3(o.x(), o.y() - urec->y_offset, o.z());
        }

        // Collect manifolds deterministically with zero per-substep heap allocations
        self->pair_life_curr.clear();
        const int num_manifolds = self->dispatcher->getNumManifolds();
        auto& sub_events = self->sub_events_scratch;
        sub_events.clear();

        for (int i = 0; i < num_manifolds; ++i) {
            btPersistentManifold* m = self->dispatcher->getManifoldByIndexInternal(i);
            const int npts = m->getNumContacts();
            if (npts <= 0) continue;

            const btCollisionObject* ob_a = m->getBody0();
            const btCollisionObject* ob_b = m->getBody1();
            auto* rec_a = static_cast<BodyRecord*>(ob_a->getUserPointer());
            auto* rec_b = static_cast<BodyRecord*>(ob_b->getUserPointer());
            // Skip ground plane (userPointer == nullptr)
            if (!rec_a || !rec_b) continue;
            if (!rec_a->has_callback && !rec_b->has_callback) continue;

            // Pick deepest penetrating / closest point
            const btManifoldPoint* best = nullptr;
            for (int p = 0; p < npts; ++p) {
                const btManifoldPoint& pt = m->getContactPoint(p);
                if (pt.getDistance() <= 0.001f) {
                    if (!best || pt.getDistance() < best->getDistance()) {
                        best = &pt;
                    }
                }
            }
            if (!best) continue;

            const uint32_t ga = rec_a->guid;
            const uint32_t gb = rec_b->guid;
            const uint64_t key = (ga < gb)
                                     ? ((static_cast<uint64_t>(ga) << 32) | gb)
                                     : ((static_cast<uint64_t>(gb) << 32) | ga);
            bool already_seen = false;
            for (const auto& kv : self->pair_life_curr) {
                if (kv.first == key) {
                    already_seen = true;
                    break;
                }
            }
            if (already_seen) {
                continue;
            }
            int32_t prev_life = 0;
            for (const auto& kv : self->pair_life_prev) {
                if (kv.first == key) {
                    prev_life = kv.second;
                    break;
                }
            }
            const int32_t life = prev_life + 1;
            self->pair_life_curr.emplace_back(key, life);

            btVector3 pa = best->getPositionWorldOnA();
            btVector3 pb = best->getPositionWorldOnB();
            btVector3 nb = best->m_normalWorldOnB;
            // Live DST (#17 §5.4): life == 1 sees pre-impact velocity; life >= 2 sees post-impulse
            btVector3 va = (life == 1)
                               ? rec_a->pre_step_vel
                               : (rec_a->body ? rec_a->body->getLinearVelocity() : btVector3(0, 0, 0));
            btVector3 vb = (life == 1)
                               ? rec_b->pre_step_vel
                               : (rec_b->body ? rec_b->body->getLinearVelocity() : btVector3(0, 0, 0));

            CContactEvent ev{};
            if (ga <= gb) {
                ev.guid_a = ga;
                ev.guid_b = gb;
                ev.pos_a[0] = pa.x(); ev.pos_a[1] = pa.y(); ev.pos_a[2] = pa.z();
                ev.pos_b[0] = pb.x(); ev.pos_b[1] = pb.y(); ev.pos_b[2] = pb.z();
                ev.normal_b[0] = nb.x(); ev.normal_b[1] = nb.y(); ev.normal_b[2] = nb.z();
                ev.pre_vel_a[0] = va.x(); ev.pre_vel_a[1] = va.y(); ev.pre_vel_a[2] = va.z();
                ev.pre_vel_b[0] = vb.x(); ev.pre_vel_b[1] = vb.y(); ev.pre_vel_b[2] = vb.z();
            } else {
                ev.guid_a = gb;
                ev.guid_b = ga;
                ev.pos_a[0] = pb.x(); ev.pos_a[1] = pb.y(); ev.pos_a[2] = pb.z();
                ev.pos_b[0] = pa.x(); ev.pos_b[1] = pa.y(); ev.pos_b[2] = pa.z();
                ev.normal_b[0] = -nb.x(); ev.normal_b[1] = -nb.y(); ev.normal_b[2] = -nb.z();
                ev.pre_vel_a[0] = vb.x(); ev.pre_vel_a[1] = vb.y(); ev.pre_vel_a[2] = vb.z();
                ev.pre_vel_b[0] = va.x(); ev.pre_vel_b[1] = va.y(); ev.pre_vel_b[2] = va.z();
            }
            ev.lifetime_in_frames = life;
            sub_events.push_back(ev);
        }

        std::sort(sub_events.begin(), sub_events.end(), [](const CContactEvent& a, const CContactEvent& b) {
            if (a.guid_a != b.guid_a) return a.guid_a < b.guid_a;
            return a.guid_b < b.guid_b;
        });
        for (const auto& ev : sub_events) {
            self->step_contacts.push_back(ev);
        }
        self->pair_life_prev.swap(self->pair_life_curr);
    }
};

} // namespace

extern "C" {

DstBulletWorld* dst_bt_world_new(const CCalibration* cal) {
    return new DstBulletWorld(*cal);
}

void dst_bt_world_free(DstBulletWorld* w) {
    delete w;
}

uint32_t dst_bt_create_body(DstBulletWorld* w, uint32_t guid) {
    uint32_t h = 0;
    if (!w->free_handles.empty()) {
        h = w->free_handles.back();
        w->free_handles.pop_back();
        w->bodies[h] = std::make_unique<BodyRecord>();
    } else {
        h = static_cast<uint32_t>(w->bodies.size());
        w->bodies.emplace_back(std::make_unique<BodyRecord>());
    }
    auto* rec = w->bodies[h].get();
    rec->handle = h;
    rec->guid = guid;
    rec->alive = true;
    rec->active = true;
    rec->collides = true;
    return h;
}

void dst_bt_remove_body(DstBulletWorld* w, uint32_t h) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    for (auto& other : w->bodies) {
        if (!other || !other->alive) continue;
        if (other->has_constrain && other->constrain_target == h) {
            other->has_constrain = false;
            other->constrain_target = 0;
        }
        if (other->has_p2p && other->p2p_target == h) {
            other->has_p2p = false;
            other->p2p_target = 0;
            w->detach_p2p(other.get());
        }
    }
    w->remove_from_world(rec);
    rec->alive = false;
    rec->body.reset();
    rec->motion_state.reset();
    rec->shape.reset();
    rec->tri_mesh.reset();
    w->free_handles.push_back(h);
}

void dst_bt_set_capsule(DstBulletWorld* w, uint32_t h, float radius, float height) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    const float r = std::max(radius, 0.001f);
    const float ht = std::max(height, 0.0f);
    rec->shape_kind = ShapeKind::Capsule;
    rec->radius = r;
    rec->height = ht;
    rec->y_offset = r + 0.5f * ht;
    rec->tri_mesh.reset();
    rec->shape = std::make_unique<btCapsuleShape>(r, ht);
    w->rebuild_rigid_body(rec);
}

void dst_bt_set_cylinder(DstBulletWorld* w, uint32_t h, float radius, float height) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    const float r = std::max(radius, 0.001f);
    const float ht = std::max(height, 0.001f);
    rec->shape_kind = ShapeKind::Cylinder;
    rec->radius = r;
    rec->height = ht;
    rec->y_offset = 0.5f * ht;
    rec->tri_mesh.reset();
    rec->shape = std::make_unique<btCylinderShape>(btVector3(r, 0.5f * ht, r));
    w->rebuild_rigid_body(rec);
}

void dst_bt_set_sphere(DstBulletWorld* w, uint32_t h, float radius) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    const float r = std::max(radius, 0.001f);
    rec->shape_kind = ShapeKind::Sphere;
    rec->radius = r;
    rec->height = 2.0f * r;
    rec->y_offset = r;
    rec->tri_mesh.reset();
    rec->shape = std::make_unique<btSphereShape>(r);
    w->rebuild_rigid_body(rec);
}

void dst_bt_set_triangle_mesh(DstBulletWorld* w, uint32_t h, const float* flat_xyz, size_t len) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->y_offset = 0.0f;
    const size_t n_tris = len / 9;
    if (n_tris == 0) {
        rec->shape_kind = ShapeKind::None;
        rec->radius = 0.0f;
        rec->height = 0.0f;
        rec->shape.reset();
        rec->tri_mesh.reset();
        w->rebuild_rigid_body(rec);
        return;
    }
    rec->shape_kind = ShapeKind::TriangleMesh;
    auto mesh = std::make_unique<btTriangleMesh>();
    float max_r2 = 0.0f;
    float min_y = std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n_tris; ++i) {
        const float* p = flat_xyz + i * 9;
        btVector3 v0(p[0], p[1], p[2]);
        btVector3 v1(p[3], p[4], p[5]);
        btVector3 v2(p[6], p[7], p[8]);
        mesh->addTriangle(v0, v1, v2, false);
        for (int k = 0; k < 3; ++k) {
            const float x = p[k * 3 + 0];
            const float y = p[k * 3 + 1];
            const float z = p[k * 3 + 2];
            max_r2 = std::max(max_r2, x * x + z * z);
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
        }
    }
    rec->radius = std::sqrt(max_r2);
    rec->height = std::max(max_y - min_y, 0.0f);
    rec->shape = std::make_unique<btBvhTriangleMeshShape>(mesh.get(), true, true);
    rec->shape->setMargin(0.0f);
    rec->tri_mesh = std::move(mesh);
    w->rebuild_rigid_body(rec);
}

float dst_bt_get_radius(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return 0.0f;
    return w->bodies[h]->radius;
}

float dst_bt_get_height(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return 0.0f;
    return w->bodies[h]->height;
}

void dst_bt_set_mass(DstBulletWorld* w, uint32_t h, float mass) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->mass = std::max(mass, 0.0f);
    w->sync_body_in_world(rec);
}

float dst_bt_get_mass(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return 0.0f;
    return w->bodies[h]->mass;
}

void dst_bt_set_temp_mass0(DstBulletWorld* w, uint32_t h, bool temp_zero) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    if (rec->temp_mass0 != temp_zero) {
        rec->temp_mass0 = temp_zero;
        w->sync_body_in_world(rec);
    }
}

void dst_bt_set_friction(DstBulletWorld* w, uint32_t h, float friction) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->friction = friction;
    if (rec->body) rec->body->setFriction(friction);
}

void dst_bt_set_damping(DstBulletWorld* w, uint32_t h, float damping) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->damping = damping;
    if (rec->body) rec->body->setDamping(damping, 0.0f);
}

void dst_bt_set_restitution(DstBulletWorld* w, uint32_t h, float restitution) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->restitution = restitution;
    if (rec->body) rec->body->setRestitution(restitution);
}

void dst_bt_set_collision_group(DstBulletWorld* w, uint32_t h, uint32_t group) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->group = group;
    w->sync_body_in_world(rec);
}

uint32_t dst_bt_get_collision_group(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return 0;
    return w->bodies[h]->group;
}

void dst_bt_set_collision_mask(DstBulletWorld* w, uint32_t h, uint32_t mask) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->mask = mask;
    w->sync_body_in_world(rec);
}

uint32_t dst_bt_get_collision_mask(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return 0;
    return w->bodies[h]->mask;
}

void dst_bt_set_local_collision_mask(DstBulletWorld* w, uint32_t h, bool has_mask, uint32_t mask) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->has_local_mask = has_mask;
    rec->local_mask = mask;
    w->sync_body_in_world(rec);
}

void dst_bt_set_collides(DstBulletWorld* w, uint32_t h, bool collides) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->collides = collides;
    w->sync_body_in_world(rec);
}

void dst_bt_set_active(DstBulletWorld* w, uint32_t h, bool active) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->active = active;
    w->sync_body_in_world(rec);
}

bool dst_bt_is_active(const DstBulletWorld* w, uint32_t h) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) return false;
    return w->bodies[h]->active;
}

void dst_bt_set_dont_remove_on_sleep(DstBulletWorld* w, uint32_t h, bool keep) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->dont_remove_on_sleep = keep;
}

void dst_bt_set_has_collision_callback(DstBulletWorld* w, uint32_t h, bool enabled) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->has_callback = enabled;
}

void dst_bt_disable_sleep_deactivation(DstBulletWorld* w, uint32_t h) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->disable_sleep_deactivation = true;
    if (rec->body) rec->body->setActivationState(DISABLE_DEACTIVATION);
}

void dst_bt_set_rotation_rad(DstBulletWorld* w, uint32_t h, float yaw_rad) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->yaw_rad = yaw_rad;
}

void dst_bt_teleport(DstBulletWorld* w, uint32_t h, float x, float y, float z) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->entity_pos = btVector3(x, y, z);
    if (rec->body) {
        btTransform tr;
        tr.setIdentity();
        tr.setOrigin(btVector3(x, y + rec->y_offset, z));
        rec->body->setWorldTransform(tr);
        if (rec->motion_state) rec->motion_state->setWorldTransform(tr);
        if (rec->in_world) {
            w->world->updateSingleAabb(rec->body.get());
            rec->body->activate(true);
        }
    }
}

void dst_bt_get_position(const DstBulletWorld* w, uint32_t h, float out[3]) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    const auto& p = w->bodies[h]->entity_pos;
    out[0] = p.x(); out[1] = p.y(); out[2] = p.z();
}

void dst_bt_set_motor_vel(DstBulletWorld* w, uint32_t h, float lx, float ly, float lz) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->motor_local = btVector3(lx, ly, lz);
    rec->motor_active = (lx != 0.0f || ly != 0.0f || lz != 0.0f);
    if (rec->body && rec->motor_active) {
        rec->body->activate(true);
    }
}

void dst_bt_get_motor_vel(const DstBulletWorld* w, uint32_t h, float out[3]) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    const auto* rec = w->bodies[h].get();
    const btVector3 v = rec->motor_override_active ? rec->motor_override_local
                        : (rec->motor_active ? rec->motor_local : btVector3(0, 0, 0));
    out[0] = v.x(); out[1] = v.y(); out[2] = v.z();
}

float dst_bt_get_motor_speed(const DstBulletWorld* w, uint32_t h) {
    float v[3];
    dst_bt_get_motor_vel(w, h, v);
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

void dst_bt_set_motor_vel_override(DstBulletWorld* w, uint32_t h, float lx, float ly, float lz) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->motor_override_active = true;
    rec->motor_override_local = btVector3(lx, ly, lz);
    if (rec->body) rec->body->activate(true);
}

void dst_bt_clear_motor_vel_override(DstBulletWorld* w, uint32_t h) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->motor_override_active = false;
    rec->motor_override_local = btVector3(0, 0, 0);
}

void dst_bt_set_motor_vel_external(DstBulletWorld* w, uint32_t h, float wx, float wy, float wz) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->motor_external = btVector3(wx, wy, wz);
    if (rec->body && rec->motor_external.length2() > 0.0f) {
        rec->body->activate(true);
    }
}

void dst_bt_set_vel(DstBulletWorld* w, uint32_t h, float wx, float wy, float wz) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    if (rec->body && rec->effective_mass() > 0.0f) {
        rec->body->setLinearVelocity(btVector3(wx, wy, wz));
        rec->body->activate(true);
    }
}

void dst_bt_get_velocity(const DstBulletWorld* w, uint32_t h, float out[3]) {
    if (h == 0 || h >= w->bodies.size() || !w->bodies[h] || !w->bodies[h]->alive || !w->bodies[h]->body) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    btVector3 v = w->bodies[h]->body->getLinearVelocity();
    out[0] = v.x(); out[1] = v.y(); out[2] = v.z();
}

void dst_bt_stop(DstBulletWorld* w, uint32_t h) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->motor_active = false;
    rec->motor_local = btVector3(0, 0, 0);
    rec->motor_override_active = false;
    rec->motor_override_local = btVector3(0, 0, 0);
    if (rec->body) {
        rec->body->setLinearVelocity(btVector3(0, 0, 0));
    }
}

void dst_bt_constrain_to(DstBulletWorld* w, uint32_t h, bool has_target, uint32_t target) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->has_constrain = has_target;
    rec->constrain_target = target;
}

void dst_bt_p2p_constrain_to(DstBulletWorld* w, uint32_t h, bool has_target, uint32_t target) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->has_p2p = has_target;
    rec->p2p_target = target;
    w->rebuild_p2p(rec);
}

void dst_bt_set_p2p_pivots(DstBulletWorld* w, uint32_t h, float ax, float ay, float az, float bx, float by, float bz) {
    BodyRecord* rec = w->get_body(h);
    if (!rec) return;
    rec->p2p_pivot_a = btVector3(ax, ay, az);
    rec->p2p_pivot_b = btVector3(bx, by, bz);
    if (rec->p2p_constraint) {
        BodyRecord* target = w->get_body(rec->p2p_target);
        const float ty_off = target ? target->y_offset : 0.0f;
        rec->p2p_constraint->setPivotA(btVector3(ax, ay - rec->y_offset, az));
        rec->p2p_constraint->setPivotB(btVector3(bx, by - ty_off, bz));
    }
}

void dst_bt_set_world_tile_walls(
    DstBulletWorld* w,
    uint32_t world_guid,
    uint32_t collision_group,
    const CTileWallSegment* segs,
    size_t count
) {
    auto it = w->wall_layers.find(collision_group);
    if (it != w->wall_layers.end()) {
        if (it->second && it->second->body) {
            w->world->removeRigidBody(it->second->body.get());
        }
        w->wall_layers.erase(it);
    }
    if (count == 0 || segs == nullptr) {
        return;
    }

    auto layer = std::make_unique<TileWallLayer>();
    layer->world_guid = world_guid;
    layer->collision_group = collision_group;
    layer->tag_record.guid = world_guid;
    layer->tag_record.alive = true;
    layer->tag_record.collides = true;
    layer->tag_record.active = true;
    layer->tag_record.has_callback = false;
    layer->tag_record.pre_step_vel = btVector3(0, 0, 0);

    layer->mesh = std::make_unique<btTriangleMesh>();
    for (size_t i = 0; i < count; ++i) {
        const auto& s = segs[i];
        const float h = std::max(s.height, 1.0f);
        btVector3 v0(s.ax, 0.0f, s.az);
        btVector3 v1(s.bx, 0.0f, s.bz);
        btVector3 v2(s.bx, h, s.bz);
        btVector3 v3(s.ax, h, s.az);
        layer->mesh->addTriangle(v0, v1, v2, false);
        layer->mesh->addTriangle(v0, v2, v3, false);
    }
    layer->shape = std::make_unique<btBvhTriangleMeshShape>(layer->mesh.get(), true, true);
    layer->shape->setMargin(0.0f);
    btTransform tr;
    tr.setIdentity();
    layer->motion_state = std::make_unique<btDefaultMotionState>(tr);
    btRigidBody::btRigidBodyConstructionInfo info(0.0f, layer->motion_state.get(), layer->shape.get());
    info.m_friction = 0.0f;
    info.m_restitution = 0.0f;
    layer->body = std::make_unique<btRigidBody>(info);
    layer->body->setUserPointer(&layer->tag_record);
    w->world->addRigidBody(layer->body.get(), static_cast<int>(collision_group), ALL_MASK);
    w->wall_layers.emplace(collision_group, std::move(layer));
}

size_t dst_bt_step(DstBulletWorld* w, float dt) {
    w->step_contacts.clear();
    const uint32_t substeps = std::max(w->cal.substeps_per_tick, 1u);
    const float sub_dt = dt / static_cast<float>(substeps);
    // Execute exact fixed substeps (maxSubSteps = 0 means single discrete step of fixedTimeStep = sub_dt)
    for (uint32_t s = 0; s < substeps; ++s) {
        w->prepare_substep_gravity(sub_dt);
        w->world->stepSimulation(sub_dt, 0, sub_dt);
    }
    return w->step_contacts.size();
}

const CContactEvent* dst_bt_contacts_ptr(const DstBulletWorld* w) {
    return w->step_contacts.empty() ? nullptr : w->step_contacts.data();
}

} // extern "C"
