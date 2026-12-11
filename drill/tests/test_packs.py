"""drill/packs.py: practice-pack games (the bots play, under the player's code), and how the practice
index keeps them apart from the player's own games."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packs      # noqa: E402
import practice   # noqa: E402

START = 0x2F0     # a Game Start payload long enough for names and codes


def slp(frames, code_list=True, chars=(20, 2), codes=("AA#1", "WAVE#666")):
    """A small .slp: Game Start (two human ports with these external character ids and connect
    codes), optionally a code list event, then `frames` Frame Start events."""
    start = bytearray(START)
    for i in range(4):
        start[0x65 + 0x24 * i] = 3
    for i, (ch, code) in enumerate(zip(chars, codes)):
        start[0x64 + 0x24 * i], start[0x65 + 0x24 * i], start[0x67 + 0x24 * i] = ch, 0, 2
        start[0x1A4 + 0x1F * i:0x1A4 + 0x1F * i + 4] = b"name"
        enc = code.replace("#", "＃").encode("shift_jis")
        start[0x220 + 0xA * i:0x220 + 0xA * i + len(enc)] = enc
    sizes = [(0x36, START), (0x3A, 12), (0x3D, 6)]
    raw = bytes([0x35, 1 + 3 * len(sizes)]) + b"".join(bytes([c]) + struct.pack(">H", n) for c, n in sizes)
    raw += bytes([0x36]) + bytes(start)
    if code_list:
        raw += bytes([0x3D]) + b"codes!"
    for f in frames:
        raw += bytes([0x3A]) + struct.pack(">iII", f, 7, 0)
    return b"{U\x03raw[$U#l" + struct.pack(">I", len(raw)) + raw + b"U\x08metadata{}}"


def test_events_walks_the_raw_element():
    ev = list(packs.events(slp([-123, -122])))
    assert [c for _, c, _ in ev] == [0x35, 0x36, 0x3D, 0x3A, 0x3A] and ev[1][2] == START


def test_the_template_gets_the_new_opponent_and_keeps_the_player(tmp_path):
    from sim_play import EXT_TO_MELEE, template_players
    src, out = tmp_path / "mine.slp", tmp_path / "tpl.slp"
    src.write_bytes(slp([-123]))
    assert packs.make_template(src, "WAVE#666", "SHEIK", out) == 0
    assert template_players(str(out)) == [(0, "SHEIK"), (1, "FOX")]
    d = out.read_bytes()
    p0 = next(o for o, c, _ in packs.events(d) if c == 0x36) + 1
    assert d[p0 + 0x67] == 0 and d[p0 + 0x67 + 0x24] == 2, "the new character's first costume; the player's is kept"
    assert d[p0 + 0x1A4:p0 + 0x1A4 + 9] == b"Sheik bot" and d[p0 + 0x220:p0 + 0x22A] == bytes(10), "nobody else's name or code stays"
    assert "WAVE" in d[p0 + 0x220 + 0xA:p0 + 0x22A + 0xA].decode("shift_jis") and len(d) == len(src.read_bytes())
    with pytest.raises(ValueError):
        packs.make_template(src, "NOBODY#0", "SHEIK", out)


def test_the_written_game_gets_the_templates_code_list(tmp_path):
    t, g, out = tmp_path / "t.slp", tmp_path / "g.slp", tmp_path / "out.slp"
    t.write_bytes(slp([-123, -122, -121]))
    g.write_bytes(slp([-123, -122, -121, -120, -119], code_list=False))
    packs.with_template_head(t, g, out)
    d = out.read_bytes()
    ev = [c for _, c, _ in packs.events(d)]
    assert ev == [0x35, 0x36, 0x3D] + [0x3A] * 5, "the template's start and code list, then the game's own frames"
    assert d.endswith(b"U\x08metadata{}}") and packs.raw_span(d)[2] == len(g.read_bytes()) - 15 - len(b"U\x08metadata{}}") + 7


def test_pick_templates_takes_the_newest_usable_game_per_stage(tmp_path):
    f = tmp_path / "a.slp"
    f.write_bytes(b"x")
    me = dict(code="WAVE#666", char="FALCO")
    h = lambda **kw: dict(dict(players=[me, dict(code="B#2", char="FOX")], stage="Battlefield", version="3.19.1", frames=6000, start="2026-11-01"), **kw)
    lib = {f"{f}|1|1": h(), f"{f}|2|2": h(start="2026-10-01", stage="Dream Land"),
           "/gone.slp|1|1": h(start="2026-12-01", stage="Final Destination"),          # the file is gone
           f"{f}|3|3": h(version="3.20.0", stage="Yoshi's Story"),                     # seeds the pack can't be made on
           f"{f}|4|4": h(players=[dict(code="WAVE#666", char="FOX"), dict(code="B#2", char="FOX")], stage="Fountain of Dreams"),
           f"{f}|5|5": h(stage="Kongo Jungle"), f"{f}|6|6": h(frames=900, stage="Pokémon Stadium")}
    assert packs.pick_templates(lib, "WAVE#666", "FALCO") == {"Battlefield": str(f), "Dream Land": str(f)}


def test_pack_games_stay_out_of_the_players_numbers_and_have_their_own_decks(tmp_path):
    it = lambda start, out="none": dict(start=start, kind="techchase", move="down air", pct=30.0, out=out, their="tech away", dmg=0.0)
    row = lambda path, opp, pack: dict(path=path, key="k", me="FALCO", opp=opp, stage="Battlefield", date="2026-12-01", last=9000,
                                       pack=pack, items=[it(200 + n, "punished" if n % 2 else "none") for n in range(30)])
    ix = practice.Index(tmp_path)
    ix.rows = {r["path"]: r for r in (row("/mine.slp", "FOX", False), row("/pack1.slp", "SHEIK", True), row("/pack2.slp", "PEACH", True))}
    ix.wanted, ix.looked = 3, True
    tc = ix.stats()["kinds"][0]
    assert tc["total"] == 30 and [o["char"] for o in tc["by_opp"]] == ["FOX"]
    assert tc["packs"] == [dict(char="PEACH", name="Peach", total=30), dict(char="SHEIK", name="Sheik", total=30)]
    gid = lambda path: path.strip("/").split(".")[0]
    assert {i["game"] for i in ix.deck(gid, kind="techchase", n=100)["items"]} == {"mine"}
    d = ix.deck(gid, kind="techchase", opp="SHEIK", pack=True, n=100)
    assert d["total"] == 30 and all(i["pack"] and i["game"] == "pack1" for i in d["items"]), "every situation of a pack game, punished by the bot or not"
    assert ix.next_ungraded()[0]["path"] == "/mine.slp"
    for n in range(30):
        ix.set_grade("/mine.slp", 200 + n, dict(error="x"))
    assert ix.next_ungraded() is None, "pack games are not graded"


def test_metadata_names_the_last_frame(tmp_path):
    from peppi_py import read_slippi   # noqa: F401  (the library reads it the same way)
    f = tmp_path / "g.slp"
    f.write_bytes(slp([-123, -122, 40, 41]))
    packs.set_metadata(f)
    d = f.read_bytes()
    assert b"lastFramel" + struct.pack(">i", 41) in d and b"startAtSU" in d and d.endswith(b"}}")
    assert [c for _, c, _ in packs.events(d)][-1] == 0x3A, "the events are untouched"
