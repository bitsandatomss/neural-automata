"""A spatial digital ecology. Every birth requires an executed tape-copy loop."""

from collections import Counter
from dataclasses import dataclass
from random import Random

OPS = "HATRWJFX"
BASE = "HATRWJF"
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


@dataclass
class Agent:
    id: int
    site: int
    tape: str
    born: int
    direction: int
    energy: int = 22
    pc: int = 0
    target: int | None = None
    register: str = ""
    buffer: str = ""


class Habitat:
    def __init__(
        self,
        size=12,
        seed=42,
        mutation=0.018,
        regen=0.19,
        lifetime=165,
        drought=1.0,
        block_write=False,
    ):
        if (
            size < 4
            or not 0 <= mutation <= 1
            or not 0 <= regen <= 1
            or lifetime < 1
            or not 0 <= drought <= 1
        ):
            raise ValueError("Invalid habitat parameters")
        self.size = size
        self.seed = seed
        self.mutation = mutation
        self.regen = regen
        self.lifetime = lifetime
        self.drought = drought
        self.block_write = block_write
        self.time = 0
        self.live = {}
        self.food = [3] * (size * size)
        self.claims = {}
        self.records = []
        self.collisions = 0
        self.writes = 0

    def spawn(self, site, tape, direction=0, parent=None):
        if not tape or set(tape) - set(OPS) or not 0 <= site < len(self.food):
            raise ValueError("Invalid tape or site")
        if site in self.live or site in self.claims:
            raise ValueError("Site occupied")
        ancestors = self.records
        prev = ancestors[parent] if parent is not None else None
        ident = len(ancestors)
        ancestors.append(
            dict(
                id=ident,
                parent=parent,
                site=site,
                tape=tape,
                born=self.time,
                died=None,
                depth=prev["depth"] + 1 if prev else 0,
                founder=prev["founder"] if prev else ident,
                changed=bool(prev and prev["tape"] != tape),
                children=0,
                faithful=0,
            )
        )
        if prev:
            prev["children"] += 1
            prev["faithful"] += int(prev["tape"] == tape)
        self.live[site] = Agent(ident, site, tape, self.time, direction % 4)

    def neighbor(self, a):
        y, x = divmod(a.site, self.size)
        dy, dx = DIRECTIONS[a.direction]
        return ((y + dy) % self.size) * self.size + (x + dx) % self.size

    def release(self, a):
        if a.target is not None:
            del self.claims[a.target]
        a.target = None
        a.buffer = a.register = ""

    def tick(self):
        self.time += 1
        # Fixed random field per site and tick keeps paired worlds synchronized.
        rng = Random((self.seed << 32) + self.time)
        order = list(range(len(self.food)))
        rng.shuffle(order)
        for site in order:
            rain, error, replacement = rng.random(), rng.random(), rng.random()
            rate = self.regen * (self.drought if 100 <= self.time < 200 else 1.0)
            if rain < rate:
                self.food[site] = min(5, self.food[site] + 1)
            a = self.live.get(site)
            if a is None or a.born == self.time:
                continue
            a.energy -= 1
            if a.energy <= 0 or self.time - a.born >= self.lifetime:
                self.release(a)
                self.records[a.id]["died"] = self.time
                del self.live[site]
                continue
            op = a.tape[a.pc]
            a.pc = (a.pc + 1) % len(a.tape)
            if op == "H" and self.food[site]:
                self.food[site] -= 1
                a.energy = min(42, a.energy + 7)
            elif op == "T":
                a.direction = (a.direction + 1) % 4
            elif op == "A" and a.target is None:
                dest = self.neighbor(a)
                if dest in self.live or dest in self.claims:
                    self.collisions += 1
                else:
                    self.claims[dest] = a.id
                    a.target = dest
            elif op == "R" and a.target is not None and len(a.buffer) < len(a.tape):
                a.register = a.tape[len(a.buffer)]
            elif op == "W" and a.register and not self.block_write:
                symbol = a.register
                if error < self.mutation:
                    options = OPS.replace(symbol, "")
                    symbol = options[int(replacement * len(options))]
                a.buffer += symbol
                a.register = ""
                self.writes += 1
            elif op == "J" and len(a.buffer) < len(a.tape):
                a.pc = 0
            elif (
                op == "F"
                and a.target is not None
                and len(a.buffer) == len(a.tape)
                and a.energy > 5
            ):
                target, tape = a.target, a.buffer
                self.release(a)
                a.energy -= 5
                self.spawn(target, tape, a.direction, a.id)

    def metrics(self):
        counts = Counter(a.tape for a in self.live.values())
        return dict(
            t=self.time,
            live=len(self.live),
            types=len(counts),
            births=sum(r["parent"] is not None for r in self.records),
            depth=max((r["depth"] for r in self.records), default=0),
            transmitting=len(
                {r["tape"] for r in self.records if r["changed"] and r["faithful"]}
            ),
            collisions=self.collisions,
            writes=self.writes,
        )

    def frame(self):
        return dict(
            **self.metrics(),
            food="".join(map(str, self.food)),
            agents=[
                [a.id, a.target, len(a.buffer), a.energy, a.pc]
                for a in self.live.values()
            ],
        )


def simulate(tape=BASE, steps=400, interval=20, record=False, opponent=BASE, **kwargs):
    if steps < 1 or interval < 1:
        raise ValueError("Steps and interval must be positive")
    world = Habitat(**kwargs)
    n = world.size
    for i in range(4):
        site = (n // 4 + (i // 2) * (n // 2)) * n + n // 4 + (i % 2) * (n // 2)
        world.spawn(site, tape if i in (0, 3) else opponent, i)
    history = []
    frames = []
    for tick in range(steps + 1):
        if tick:
            world.tick()
        if tick % interval == 0 or tick == steps:
            row = world.metrics()
            row["candidate"] = sum(
                world.records[a.id]["founder"] in (0, 3) for a in world.live.values()
            )
            history.append(row)
        if record and (tick % 4 == 0 or tick == steps):
            frames.append(world.frame())
    return dict(history=history, frames=frames, records=world.records)
