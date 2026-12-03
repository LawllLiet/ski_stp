"""Table-driven MC column constraints for the optional subspace mode.

One column and one color are modeled by enumerating the reachable linear
subspaces in ``mc_subspace_reference``.  The main model selects these rules
with ``--mc-subspace``.  Each input color bit is treated as an independent
local formal variable; the model does not establish independence
or the consistency of constants between different columns or rounds.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import stp_backend as gp
from stp_backend import GRB
from mc_subspace_reference import enumerate_mc


# Each mask names the four input cells appearing in an output XOR.  A white
# input masks the whole output, as in the existing gate rules.
OUTPUT_MASKS = {
    "forward": ((0, 2, 3), (0,), (1, 2), (0, 2)),
    "backward": ((1,), (1, 2, 3), (1, 3), (0, 3)),
}


@dataclass(frozen=True)
class TableState:
    """One input/row-space state and an executable witness of its selection."""
    white: tuple
    present: tuple
    basis: tuple
    output: tuple
    steps: tuple
    gate_order: tuple
    triple_pair: tuple

    @property
    def rank(self):
        return len(self.basis)


@lru_cache(maxsize=None)
def column_states(direction):
    """Return all local states, with one witness per input and row space.

    Input cells take the three mutually exclusive states other/color/white.
    Each recorded vector uses bit i for input cell i.  Known constants are
    omitted, and right-hand sides are assumed mutually consistent.
    """
    if direction not in OUTPUT_MASKS:
        raise ValueError("direction must be forward or backward")
    states = {}
    for cells in product(range(3), repeat=4):
        present = tuple(int(cell == 1) for cell in cells)
        white = tuple(int(cell == 2) for cell in cells)
        for result in enumerate_mc(present, direction, white_mask=white,
                                   forbid_fixed_inputs=True):
            visible = tuple(
                0 if any(white[i] for i in indices) else result.output[j][1]
                for j, indices in enumerate(OUTPUT_MASKS[direction])
            )
            key = white, present, result.basis, visible
            states.setdefault(key, TableState(white, present, result.basis,
                                               visible, result.steps, result.order,
                                               result.pair))
    return tuple(states.values())


@dataclass
class ColumnModel:
    """Rank variables and selectors; call ``audit`` after assigning a model."""
    direction: str
    inputs: tuple
    outputs: tuple
    rank_b: object
    rank_r: object
    selections_b: tuple
    selections_r: tuple

    def audit(self):
        out = {}
        for color, rank, selections in (
            ("blue", self.rank_b, self.selections_b),
            ("red", self.rank_r, self.selections_r),
        ):
            selected = [(var, state) for var, state in selections if round(var.X) == 1]
            if len(selected) != 1:
                raise ValueError(f"{color}: expected exactly one selected MC state")
            variable, state = selected[0]
            if round(rank.X) != state.rank:
                raise ValueError(f"{color}: rank does not match selected state")
            out[color] = {
                "direction": self.direction,
                "selector": variable.name,
                "rank": state.rank,
                "input_white": list(state.white),
                "input_present": list(state.present),
                "basis": list(state.basis),
                "output_present": list(state.output),
                "witness_steps": [list(step) for step in state.steps],
                "gate_order": list(state.gate_order),
                "triple_pair": list(state.triple_pair),
            }
        return out


def add_mc_column(model, inputs, outputs, direction, name):
    """Constrain one column and return separate blue and red rank variables.

    ``inputs`` and ``outputs`` follow forward (a,b,c,d)->(alpha,beta,gamma,eta)
    or backward (alpha,beta,gamma,eta)->(a,b,c,d) order, respectively.  Cell
    objects must provide binary ``b``, ``red`` and ``w`` fields.  Callers must
    not also apply the old MC gate/duplicate consumption constraints.
    """
    if len(inputs) != 4 or len(outputs) != 4:
        raise ValueError("MC column requires exactly four inputs and outputs")
    if direction not in OUTPUT_MASKS:
        raise ValueError("direction must be forward or backward")
    states = column_states(direction)

    for i, positions in enumerate(OUTPUT_MASKS[direction]):
        model.addGenConstrOr(outputs[i].w, [inputs[j].w for j in positions],
                             name=f"{name}_out{i}_white")

    def color_model(field, color):
        selections = tuple(
            (model.addVar(vtype=GRB.BINARY, name=f"{name}_{color}_s{k}"), state)
            for k, state in enumerate(states)
        )
        model.addConstr(gp.quicksum(var for var, _ in selections) == 1,
                        name=f"{name}_{color}_one")
        for i in range(4):
            model.addConstr(inputs[i].w == gp.quicksum(
                var for var, state in selections if state.white[i]),
                name=f"{name}_{color}_in{i}_white")
            model.addConstr(getattr(inputs[i], field) == gp.quicksum(
                var for var, state in selections if state.present[i]),
                name=f"{name}_{color}_in{i}")
            model.addConstr(getattr(outputs[i], field) == gp.quicksum(
                var for var, state in selections if state.output[i]),
                name=f"{name}_{color}_out{i}")
        rank = model.addVar(lb=0, ub=4, vtype=GRB.INTEGER,
                            name=f"{name}_{color}_rank")
        model.addConstr(rank == gp.quicksum(var * state.rank
                                             for var, state in selections),
                        name=f"{name}_{color}_rank_eq")
        return rank, selections

    rank_b, sel_b = color_model("b", "B")
    rank_r, sel_r = color_model("red", "R")
    return ColumnModel(direction, tuple(inputs), tuple(outputs), rank_b, rank_r, sel_b, sel_r)
