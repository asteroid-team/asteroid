import pytest
import torch
from torch import nn, optim
from torch.utils import data
from pytorch_lightning import Trainer


from asteroid.engine.system import System
from asteroid.utils.test_utils import DummyDataset
from asteroid.engine.schedulers import NoamScheduler, DPTNetScheduler


def common_setup():
    model = nn.Sequential(nn.Linear(10, 10), nn.ReLU())
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    dataset = DummyDataset()
    loader = data.DataLoader(dataset, batch_size=2, num_workers=4)
    trainer = Trainer(max_epochs=1, fast_dev_run=True)
    return model, optimizer, loader, trainer


def test_state_dict():
    """Load and serialize scheduler."""
    model, optimizer, loader, trainer = common_setup()
    sched = NoamScheduler(optimizer, d_model=10, warmup_steps=100)
    state_dict = sched.state_dict()
    sched.load_state_dict(state_dict)
    state_dict_c = sched.state_dict()
    assert state_dict == state_dict_c
    # Test zero_grad
    sched.zero_grad()


def test_noam_scheduler():
    model, optimizer, loader, trainer = common_setup()
    scheduler = {
        "scheduler": NoamScheduler(optimizer, d_model=10, warmup_steps=100),
        "interval": "step",
    }

    system = System(
        model,
        optimizer,
        loss_func=nn.MSELoss(),
        train_loader=loader,
        val_loader=loader,
        scheduler=scheduler,
    )
    trainer.fit(system)
    # Test `as_tensor` for `plot`
    scheduler["scheduler"].as_tensor()


def test_dptnet_scheduler():
    model, optimizer, loader, trainer = common_setup()

    scheduler = {
        "scheduler": DPTNetScheduler(optimizer, d_model=10, steps_per_epoch=6, warmup_steps=4),
        "interval": "step",
    }

    system = System(
        model,
        optimizer,
        loss_func=nn.MSELoss(),
        train_loader=loader,
        val_loader=loader,
        scheduler=scheduler,
    )
    trainer.fit(system)
    # Test `as_tensor` for `plot`
    scheduler["scheduler"].as_tensor()


def _make_scheduler(name):
    optimizer = optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    if name == "noam":
        return NoamScheduler(optimizer, d_model=10, warmup_steps=20)
    return DPTNetScheduler(optimizer, d_model=10, steps_per_epoch=6, warmup_steps=20)


def _run(scheduler, n_steps):
    lrs = []
    for _ in range(n_steps):
        scheduler.step()
        lrs.append(scheduler.optimizer.param_groups[0]["lr"])
    return torch.tensor(lrs)


@pytest.mark.parametrize("name", ["noam", "dptnet"])
@pytest.mark.parametrize("n_steps_before", [0, 45])
def test_as_tensor_keeps_state(name, n_steps_before):
    """Looking at the schedule must not change the learning rates used in training."""
    expected = _run(_make_scheduler(name), 100)
    scheduler = _make_scheduler(name)
    _run(scheduler, n_steps_before)
    state = scheduler.state_dict()

    torch.testing.assert_close(scheduler.as_tensor(stop=100), expected)
    assert scheduler.state_dict() == state
    torch.testing.assert_close(_run(scheduler, 100 - n_steps_before), expected[n_steps_before:])


@pytest.mark.parametrize("name", ["noam", "dptnet"])
def test_as_tensor_start(name):
    expected = _run(_make_scheduler(name), 100)
    torch.testing.assert_close(_make_scheduler(name).as_tensor(30, 100), expected[30:])
