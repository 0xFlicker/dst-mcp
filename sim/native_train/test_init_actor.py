"""Actor transfer starts a new PPO run with only the prior policy."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from .model import DstNativeV1ActorCritic, save_checkpoint
from .ppo import Curriculum, PPOConfig, main, ppo_update, train_ppo
from .test_native_train import SMALL


class InitActorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent = self.root / "source" / "latest.pt"
        self.cfg = PPOConfig(model=replace(SMALL, aux_heads=True), device="cpu", num_envs=2,
                             total_steps=4, rollout_len=2, bptt_len=2, num_minibatches=1,
                             ppo_epochs=1, eval_episodes=1, eval_steps=1, eval_telemetry=False,
                             out_dir=self.root / "new", init_actor=self.parent)

    def test_actor_only_and_pinned_parent(self):
        cfg = self.cfg
        source = replace(cfg, seed=777, init_actor=None, out_dir=self.parent.parent)
        with patch("sim.train_monitor.reporter.TrainingReporter.from_env", return_value=None), \
                redirect_stdout(io.StringIO()):
            original, _ = train_ppo(source)
        torch.manual_seed(cfg.seed)
        fresh = DstNativeV1ActorCritic(cfg.model)

        def first_update(model, rollout, actor_opt, critic_opt, config, progress, *args, **kwargs):
            self.assertEqual(progress, 0.)
            self.assertFalse(actor_opt.state)
            self.assertFalse(critic_opt.state)
            for module, expected in ((model.actor, original.actor), (model.critic, fresh.critic),
                                     (model.aux_heads, fresh.aux_heads)):
                for x, y in zip(module.parameters(), expected.parameters(), strict=True):
                    self.assertTrue(torch.equal(x, y))
            return ppo_update(model, rollout, actor_opt, critic_opt, config, progress, *args, **kwargs)

        def reporter(**kwargs):
            self.assertEqual(kwargs["start_step"], 0)
            self.assertEqual(kwargs["start_update"], 0)
            self.assertEqual(kwargs["params"]["initialization"], "init_actor")
            pin = kwargs["parent_checkpoint"]
            self.assertNotEqual(pin, self.parent)
            self.assertEqual(pin.read_bytes(), self.parent.read_bytes())
            return None

        with patch("sim.train_monitor.reporter.TrainingReporter.from_env", side_effect=reporter), \
                patch("sim.native_train.ppo.ppo_update", side_effect=first_update) as update, \
                patch("sim.native_train.ppo.Curriculum", wraps=Curriculum) as curriculum, \
                redirect_stdout(io.StringIO()):
            _, state = train_ppo(replace(cfg, tracker_url="http://localhost"))
        curriculum.assert_called_once_with(cfg.seed, None)
        update.assert_called_once()
        self.assertEqual((state["steps"], state["update"], state["seed"]), (4, 1, cfg.seed))
        self.assertFalse(list((cfg.out_dir / ".tracker_snapshots").glob("*.pt")))
        self.assertTrue((cfg.out_dir / "best.pt").is_file())

    def test_strict_model_and_shard(self):
        model = DstNativeV1ActorCritic(self.cfg.model)
        save_checkpoint(self.parent, model, training_state={"shard": "caves"})
        with self.assertRaisesRegex(ValueError, "init_actor shard mismatch"):
            train_ppo(self.cfg)
        with self.assertRaisesRegex(ValueError, "architecture mismatch"):
            train_ppo(replace(self.cfg, model=SMALL))
        self.assertFalse(self.cfg.out_dir.exists())

    def test_cli_and_exclusive_resume(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            replace(self.cfg, resume=self.parent)
        with patch("sim.native_train.ppo.train_ppo") as train:
            main(["--init-actor", str(self.parent)])
            self.assertEqual(train.call_args.args[0].init_actor, self.parent)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--resume", "latest.pt", "--init-actor", str(self.parent)])
