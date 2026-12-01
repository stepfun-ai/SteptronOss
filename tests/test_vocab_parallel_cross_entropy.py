import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from steptronoss.core.parallel_state import PM
from steptronoss.core.tensor_parallel import vocab_parallel_cross_entropy


def _check_smoothed_loss(rank, world_size, init_method):
    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=init_method)
    try:
        PM.initialize(backend="gloo")
        PM.new_parallel("TP", [list(range(world_size))])
        # Unequal shard means, with a valid class whose softmax underflows in fp32.
        full = torch.tensor([[[1.0, -200.0, 4.0, 2.0]], [[0.5, 3.0, -1.0, 5.0]]], requires_grad=True)
        target = torch.tensor([[0], [3]])
        vocab_size = full.size(-1)

        for alpha in (0.0, 0.2):
            shard = full.detach().chunk(world_size, dim=-1)[rank].contiguous().requires_grad_()
            loss, _ = vocab_parallel_cross_entropy(shard, target, label_smoothing=alpha)
            probabilities = torch.full_like(full, alpha / (vocab_size - 1))
            probabilities.scatter_(-1, target.unsqueeze(-1), 1.0 - alpha)
            reference = -(probabilities * full.log_softmax(dim=-1)).sum(dim=-1)
            weights = torch.tensor([[1.0], [0.25]])
            grad = torch.autograd.grad(reference, full, weights)[0].chunk(world_size, dim=-1)[rank]
            loss.backward(weights)
            torch.testing.assert_close(loss, reference)
            torch.testing.assert_close(shard.grad, grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu
def test_vocab_parallel_cross_entropy_matches_dense(tmp_path):
    mp.spawn(_check_smoothed_loss, args=(2, (tmp_path / "rendezvous").as_uri()), nprocs=2)
