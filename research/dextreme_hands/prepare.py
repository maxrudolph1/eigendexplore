import os, json, shutil, xml.etree.ElementTree as ET
from pathlib import Path

r, h = map(Path, [os.environ["HAND_WORK"], os.environ["DEX_HOST"]])
for hand in ["wuji", "sharpa"]:
    c = json.load(open(f"src/action_bench/assets/{hand}/retarget.json"))
    host = r / ("host-" + hand)
    if host.exists():
        raise FileExistsError(host)

    shutil.copytree(h / "isaacgymenvs", host / "isaacgymenvs")
    (host / "assets").mkdir()
    (host / "assets/urdf").symlink_to(h / "assets/urdf")
    (host / "assets" / hand).symlink_to(r / hand)
    e = ET.parse(r / (hand + ".urdf"))
    for mesh in e.findall(".//mesh"):
        name = Path(mesh.get("filename")).name
        assert (r / hand / name).stat().st_size > 256, name
        mesh.set("filename", name)
    for elem in e.findall("mujoco"):
        e.getroot().remove(elem)
    for i, m in enumerate(e.findall(".//material")):
        if not m.get("name"):
            m.set("name", "material" + str(i))
    e.write(r / hand / "hand.urdf")
    tips = (
        [f"right_finger{i}_tip_link" for i in range(1, 6)]
        if hand == "wuji"
        else [
            "right_" + s + "_elastomer"
            for s in ("thumb", "index", "middle", "ring", "pinky")
        ]
    )
    names = c["joint_names"]
    assert set(names) == {
        j.get("name") for j in e.findall("joint") if j.get("type") != "fixed"
    }
    t = (h / "isaacgymenvs/tasks/dextreme/allegro_hand_dextreme.py").read_text()
    t = t.replace(
        '[s+"_link_3" for s in ["index", "middle", "ring", "thumb"]]', repr(tips)
    )
    t = t.replace('"palm_link"', repr(c["root_link"])).replace(
        "num_dofs = 16", "num_dofs = " + str(len(names))
    )
    t = t.replace("trailing_dim=16", "trailing_dim=self.num_actions").replace(
        '["numEnvs"], 16, dtype', '["numEnvs"], self.num_actions, dtype'
    )
    a = t.index("        hand_start_pose.r =")
    b = t.index("        object_start_pose =", a)
    t = (
        t[:a]
        + """        hand_start_pose.r = gymapi.Quat(0.5, -0.5, 0.5, 0.5)

"""
        + t[b:]
    )
    t = t.replace(
        "        # create fingertip force sensors",
        f"""        names = self.gym.get_asset_dof_names(hand_asset)
        print("Hand joints", names, "tips", self.fingertip_handles, "shapes", self.num_hand_shapes)
        assert set(names) == set({names!r}) and len(names) == self.num_actions
        assert min(self.fingertip_handles) >= 0 and self.num_hand_shapes >= 26
        # create fingertip force sensors""",
    )
    t = t.replace(
        "self.hand_dof_default_pos.append(0.0)",
        "self.hand_dof_default_pos.append(float(np.clip(0., hand_dof_props['lower'][i], hand_dof_props['upper'][i])))",
    ).replace(
        "self.hand_default_dof_pos = torch.zeros(self.num_hand_dofs, dtype=torch.float, device=self.device)",
        "self.hand_default_dof_pos = self.hand_dof_default_pos",
    )
    (host / "isaacgymenvs/tasks/dextreme/allegro_hand_dextreme.py").write_text(t)
    (host / "source.json").write_text(json.dumps(c["urdf"]))
    order = host / "joint_order.json"
    expected = json.loads(Path(__file__).with_name(hand + ".json").read_text())[
        "joints"
    ]
    assert set(expected) == set(names)
    order.write_text(json.dumps(expected, indent=2))
    t = t.replace(
        "        assert set(names) ==",
        f"        assert list(names) == {expected!r}\n        assert set(names) ==",
    )
    (host / "isaacgymenvs/tasks/dextreme/allegro_hand_dextreme.py").write_text(t)
