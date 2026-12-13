import torch

from neural_automata.ca import ElementaryCA, LifeLikeCA


def test_rule_90_sierpinski():
    ca = ElementaryCA(rule=90, length=9)
    state = torch.zeros(1, 1, 1, 9)
    state[0, 0, 0, 4] = 1.0
    trajectory = ca.rollout(state, torch.tensor([90]), 2)
    expected = torch.tensor(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0, 0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(trajectory[0, :, 0, 0], expected)


def test_rule_zero_and_255():
    ca = ElementaryCA(length=16)
    state = (torch.rand(1, 1, 1, 16) > 0.5).float()
    assert ca.step(state, torch.tensor([0])).sum() == 0
    assert ca.step(state, torch.tensor([255])).sum() == 16


def test_rule_184_conserves_ones():
    ca = ElementaryCA(length=32)
    state = (torch.rand(4, 1, 1, 32) > 0.5).float()
    before = state.sum(dim=-1)
    after = ca.step(state, torch.tensor([184, 184, 184, 184])).sum(dim=-1)
    assert torch.equal(before, after)


def test_batch_rules_match_individual_rules():
    ca = ElementaryCA(length=24)
    state = (torch.rand(3, 1, 1, 24) > 0.5).float()
    rules = torch.tensor([30, 90, 110])
    batched = ca.step(state, rules)
    for index, rule in enumerate(rules):
        individual = ca.step(state[index : index + 1], rule.reshape(1))
        assert torch.equal(batched[index : index + 1], individual)


def test_life_glider_moves_one_cell_diagonally():
    ca = LifeLikeCA(birth=[3], survive=[2, 3], size=16)
    state = torch.zeros(1, 1, 16, 16)
    state[0, 0, 5, 5] = 1
    state[0, 0, 6, 6] = 1
    state[0, 0, 7, 4] = 1
    state[0, 0, 7, 5] = 1
    state[0, 0, 7, 6] = 1
    rules = ca.encode_rule([3], [2, 3]).reshape(1, -1)
    trajectory = ca.rollout(state, rules, 4)
    expected = torch.zeros(16, 16)
    expected[6, 6] = 1
    expected[7, 7] = 1
    expected[8, 5] = 1
    expected[8, 6] = 1
    expected[8, 7] = 1
    assert torch.equal(trajectory[0, -1, 0], expected)


def test_life_block_is_still():
    ca = LifeLikeCA(birth=[3], survive=[2, 3], size=12)
    state = torch.zeros(1, 1, 12, 12)
    state[0, 0, 2:4, 2:4] = 1
    rules = ca.encode_rule([3], [2, 3]).reshape(1, -1)
    trajectory = ca.rollout(state, rules, 5)
    assert torch.equal(trajectory[0, 0], trajectory[0, -1])
