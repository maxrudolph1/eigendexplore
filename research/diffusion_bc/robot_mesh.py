import xml.etree.ElementTree as ET

import numpy as np
import pytorch_kinematics as pk
import torch
import trimesh
from scipy.spatial.transform import Rotation

COLORS = ["#ed8954", "#64a7e9", "#63bd93", "#b489df", "#cc7086"]


def robot_mesh(urdf, names, qpos):
    chain = pk.build_chain_from_urdf(urdf.read_bytes())
    order = [names.index(name) for name in chain.get_joint_parameter_names()]
    transforms = chain.forward_kinematics(torch.from_numpy(qpos[:, order]))
    vertices, triangles, triangle_colors = [], [], []
    offset = 0
    for link in ET.parse(urdf).getroot().findall("link"):
        name = link.get("name")
        for visual in link.findall("visual"):
            mesh_element = visual.find("geometry/mesh")
            if mesh_element is None:
                continue
            mesh = trimesh.load_mesh(urdf.parent / mesh_element.get("filename"), process=False)
            points = np.asarray(mesh.vertices) * np.fromstring(mesh_element.get("scale", "1 1 1"), sep=" ")
            origin = visual.find("origin")
            if origin is not None:
                rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
                points = rotation.apply(points) + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform = transforms[name].get_matrix().detach().numpy()
            vertices.append(points @ transform[:, :3, :3].transpose(0, 2, 1) + transform[:, None, :3, 3])
            triangles.append(mesh.faces + offset)
            offset += len(points)
            if name.startswith("link_"):
                joint = int(name.split("_")[1].split(".")[0])
                color = COLORS[{0: 1, 1: 2, 2: 3, 3: 0}[joint // 4]]
            else:
                color = "#9eabbc"
            triangle_colors.extend([color] * len(mesh.faces))
    return np.concatenate(vertices, axis=1), np.concatenate(triangles), triangle_colors
