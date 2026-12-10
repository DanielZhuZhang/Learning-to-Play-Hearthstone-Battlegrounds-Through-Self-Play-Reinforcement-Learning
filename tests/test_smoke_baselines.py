"""The smoke opponents must follow different priorities and preserve legal targets."""
from types import SimpleNamespace
import random

import pytest

from hsbg.game.legal import RecruitAction, RecruitActionKind as K
from scripts.smoke_baselines import ScriptedPolicy


def policy(upgrade_first=False, board_size=0):
    player = SimpleNamespace(
        board=[object()] * board_size,
        shop=[
            SimpleNamespace(offer_id="weak", definition_id="a", attack_bonus=0, health_bonus=0),
            SimpleNamespace(offer_id="strong", definition_id="b", attack_bonus=0, health_bonus=0),
        ],
    )
    env = SimpleNamespace(
        engine=SimpleNamespace(player_state=lambda seat: player),
        profile=SimpleNamespace(rules=SimpleNamespace(board_limit=7)),
        cards=[SimpleNamespace(card_id="a", attack=1, health=1),
               SimpleNamespace(card_id="b", attack=3, health=4)],
    )
    return ScriptedPolicy(env, "player-2", upgrade_first)


@pytest.mark.parametrize("upgrade_first,expected", [(False, K.BUY), (True, K.UPGRADE_TAVERN)])
def test_priority_and_strongest_available_purchase(upgrade_first, expected):
    choices = [RecruitAction(K.BUY, "weak"), RecruitAction(K.BUY, "strong"),
               RecruitAction(K.UPGRADE_TAVERN), RecruitAction(K.END_RECRUIT)]
    chosen = policy(upgrade_first).choose_action(choices, random.Random(0))
    assert chosen in choices
    assert chosen.kind == expected
    if chosen.kind == K.BUY:
        assert chosen.target_id == "strong"


@pytest.mark.parametrize("upgrade_first", [False, True])
def test_play_preserves_legal_battlecry_target(upgrade_first):
    targeted = RecruitAction(K.PLAY, "hand-minion", "board-target")
    choices = [RecruitAction(K.UPGRADE_TAVERN), targeted, RecruitAction(K.END_RECRUIT)]
    assert policy(upgrade_first).choose_action(choices, random.Random(0)) == targeted


def test_full_board_ends_instead_of_filling_hand():
    end = RecruitAction(K.END_RECRUIT)
    choices = [RecruitAction(K.BUY, "strong"), RecruitAction(K.FREEZE), end]
    assert policy(board_size=7).choose_action(choices, random.Random(0)) == end


def test_does_not_invent_unavailable_actions():
    end = RecruitAction(K.END_RECRUIT)
    assert policy().choose_action([end], random.Random(0)) == end
    with pytest.raises(AssertionError, match="No supported legal action"):
        policy().choose_action([], random.Random(0))
