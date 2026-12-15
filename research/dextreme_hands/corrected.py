from pathlib import Path
import json, os, shutil
import numpy as np
from action_bench import load_eigendexplore
from action_bench.hands import load_hand_layout
from action_bench.catalog import basis_entry

root = Path(os.environ["HAND_WORK"])
base = root / "corrected-ppo"
base.mkdir()
for h in ("wuji", "sharpa"):
    src = root / ("host-" + h)
    dest = base / src.name
    names = json.loads((src / "joint_order.json").read_text())
    data = {
        k: np.asarray(v)
        for k, v in json.loads(
            Path(__file__).with_name(h + ".json").read_text()
        ).items()
    }
    layout = load_hand_layout(h + "_right")
    assert (
        names == list(data["joints"])
        and len(set(names)) == len(names)
        and set(names) == set(layout.joint_names)
    )
    for k, v in [("lo", layout.joint_lower), ("hi", layout.joint_upper)]:
        np.testing.assert_allclose(
            data[k], [v[layout.joint_names.index(n)] for n in names], atol=1e-6
        )
    noise = load_eigendexplore(
        h,
        action_joint_names=names,
        coordinate_scale=(data["hi"] - data["lo"]) / 2,
        eigen_rms=0.5**0.5,
        spectrum_power=1.0,
    )
    assert noise.basis.shape == (9, len(names))
    params = dict(
        basis=noise.basis.tolist(),
        eigen_sigma=noise.log_scale.detach().exp().tolist(),
        iid_sigma=[0.5**0.5] * len(names),
    )
    np.testing.assert_allclose(
        np.mean(
            np.sum(
                (noise.basis.numpy() * np.array(params["eigen_sigma"])[:, None]) ** 2,
                axis=0,
            )
        ),
        0.5,
        atol=1e-6,
    )
    (base / (h + ".json")).write_text(json.dumps(params, allow_nan=False))
    pairs = (
        [("right_palm_link", f"right_finger{k}_link2") for k in range(2, 6)]
        if h == "wuji"
        else [("right_hand_C_MC", "right_thumb_MC")]
    )
    (base / (h + "-meta.json")).write_text(
        json.dumps(
            dict(
                joints=names, excluded_pairs=pairs, artifact=basis_entry(h).artifact_id
            ),
            indent=2,
        )
    )
    shutil.copytree(
        src, dest, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")
    )
    file = dest / "isaacgymenvs/tasks/dextreme/allegro_hand_dextreme.py"
    s = file.read_text()
    marker = "            self.hand_start_states.append("
    assert s.count(marker) == 1
    patch = """            if i == 0:
                pairs = PAIRS
                bodies = self.gym.get_asset_rigid_body_names(hand_asset)
                spans = self.gym.get_asset_rigid_body_shape_indices(hand_asset)
                mapping = {b:list(range(z.start,z.start+z.count)) for b,z in zip(bodies,spans)}
                filters = [0]*self.num_hand_shapes
                for k,(a,b) in enumerate(pairs):
                    assert len(mapping[a]) == len(mapping[b]) == 1
                    for index in mapping[a]+mapping[b]:
                        filters[index] |= 1 << k
                print('Excluded self-collision pairs', pairs)
            props = self.gym.get_actor_rigid_shape_properties(env_ptr,hand_actor)
            assert len(props)==len(filters) and not any(x.filter for x in props)
            for prop,bits in zip(props,filters):
                prop.filter = bits
            self.gym.set_actor_rigid_shape_properties(env_ptr,hand_actor,props)
            assert [p.filter for p in self.gym.get_actor_rigid_shape_properties(env_ptr,hand_actor)] == filters
""".replace(
        "PAIRS", repr(pairs)
    )
    file.write_text(s.replace(marker, patch + marker))
    print(h, noise.basis.shape, pairs)
