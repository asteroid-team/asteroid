from torch import nn, optim
from torch.utils import data
from pytorch_lightning import Trainer

from asteroid.engine.system import System
from asteroid.utils.test_utils import DummyDataset


def test_system():
    model = nn.Sequential(nn.Linear(10, 10), nn.ReLU())
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    dataset = DummyDataset()
    loader = data.DataLoader(dataset, batch_size=2, num_workers=4)
    system = System(
        model,
        optimizer,
        loss_func=nn.MSELoss(),
        train_loader=loader,
        val_loader=loader,
        scheduler=scheduler,
    )
    trainer = Trainer(
        max_epochs=1, fast_dev_run=True, accelerator="cpu", strategy="ddp", devices="auto"
    )
    trainer.fit(system)


def test_system_no_scheduler():
    model = nn.Sequential(nn.Linear(10, 10), nn.ReLU())
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = None
    dataset = DummyDataset()
    loader = data.DataLoader(dataset, batch_size=2, num_workers=4)
    system = System(
        model,
        optimizer,
        loss_func=nn.MSELoss(),
        train_loader=loader,
        val_loader=loader,
        scheduler=scheduler,
    )
    trainer = Trainer(
        max_epochs=1, fast_dev_run=True, accelerator="cpu", strategy="ddp", devices="auto"
    )
    trainer.fit(system)


class RankLossSystem(System):
    """System whose loss is the rank of the process computing it."""

    def common_step(self, batch, batch_nb, train=True):
        loss = super().common_step(batch, batch_nb, train=train)
        return 0 * loss + self.global_rank


def test_val_loss_is_averaged_across_processes(tmp_path, monkeypatch):
    # Don't reuse the port still held by the process group of a previous DDP test.
    monkeypatch.delenv("MASTER_PORT", raising=False)
    model = nn.Linear(10, 10)
    loader = data.DataLoader(DummyDataset(), batch_size=2)
    system = RankLossSystem(
        model,
        optim.Adam(model.parameters(), lr=1e-3),
        loss_func=nn.MSELoss(),
        train_loader=loader,
        val_loader=loader,
    )
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=2,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        default_root_dir=tmp_path,
        accelerator="cpu",
        strategy="ddp_spawn",
        devices=2,
    )
    trainer.fit(system)
    # Ranks 0 and 1 have losses of 0 and 1: without reduction, rank 0 would report 0.
    assert trainer.callback_metrics["val_loss"].item() == 0.5


def test_config_to_hparams():
    conf = {"data": {"a": 1, "b": 2}, "nnet": {"c": 3}, "optim": {"d": None, "e": [1, 2, 3]}}
    System.config_to_hparams(conf)
