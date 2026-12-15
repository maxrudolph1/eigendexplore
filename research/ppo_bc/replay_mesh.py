"""Headless EGL replay of the measured body poses in a DeXtreme rollout."""

import xml.etree.ElementTree as ET

import moderngl as gl
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

VERT = """
#version 330
in vec3 p, n, color;
in float joint;
uniform mat4 poses[32];
uniform mat3 view;
uniform vec3 center;
uniform vec2 span;
uniform vec2 target;
uniform int count;
out vec3 normal, base, pos;
flat out int cube;
void main() {
    int i=int(joint);
    mat4 m=poses[i];
    normal=normalize(view*mat3(m)*n);
    vec3 world=(m*vec4(p,1)).xyz;
    base=color;
    pos=p;
    cube=i>=count ? 1:0;
    vec3 coord=view*(world-center);
    if (i==count+1) {
        coord=view*mat3(m)*p*0.63+vec3(target,0.30);
    }
    gl_Position=vec4(coord.xy/span*2.,-coord.z,1.);
}
"""
FRAG = """
#version 330
in vec3 normal,base,pos;
flat in int cube;
out vec4 rgba;
void main(){
    vec3 n=normalize(normal);
    vec3 light=normalize(vec3(-.52,.78,.55));
    vec3 rim=normalize(vec3(.7,.48,-.32));
    float ndl=max(dot(n,light),0.);
    float shine=pow(max(dot(normalize(light+vec3(0,0,1)),n),0.),28.);
    float edge=pow(1.-abs(n.z),3.);
    float side=max(dot(n,rim),0.);
    vec3 c=base*(.51+.5*ndl+.095*n.y)+vec3(.53,.73,.95)*(.18*edge+.23*side)+.28*shine;
    if(cube==1){
        vec3 a=abs(pos)/.0325;
        float s=min(max(a.x,a.y),min(max(a.y,a.z),max(a.x,a.z)));
        c=mix(base*(.77+.23*ndl)+.085*shine,vec3(.065,.09,.135),smoothstep(.91,.96,s));
    }
    rgba=vec4(c,1);
}
"""
POST = """
#version 330
uniform sampler2D rgb, dep;
in vec2 uv;
out vec4 outcolor;
void main(){
    float z=texture(dep,uv).r;
    vec3 bg=mix(vec3(.039,.063,.107),vec3(.119,.174,.245),max(0.,1.-1.5*length(uv-vec2(.52,.56))));
    if(z>.99){outcolor=vec4(bg,1);return;}
    vec3 c=texture(rgb,uv).rgb;
    float ao=0.;
    for(int i=0;i<16;i++){
        float a=float(i)*2.39996;
        float r=(float(i)+1.)*.00155;
        float dz=z-texture(dep,uv+r*vec2(cos(a),sin(a))).r;
        ao+=smoothstep(.0004,.002,dz)*(1.-smoothstep(.005,.019,dz));
    }
    outcolor=vec4(c*(1.-.033*ao),1);
}
"""


def mesh_data(urdf, links):
    links_xml = {l.get("name"): l for l in ET.parse(urdf).findall("link")}
    vertices = []

    def add(mesh, i, color):
        v = mesh.triangles.reshape(-1, 3)
        normals = mesh.face_normals.repeat(3, axis=0)
        vertices.append(
            np.column_stack((v, normals, np.broadcast_to(color, v.shape), np.full(len(v), i)))
        )

    for i, name in enumerate(links):
        for visual in links_xml[name].findall("visual"):
            asset = visual.find("geometry/mesh")
            file = urdf.parent / asset.get("filename")
            if not file.exists():
                file = urdf.parent.parent / asset.get("filename")
            m = trimesh.load(file, force="mesh", process=False, skip_materials=True)
            origin = visual.find("origin")
            if origin is not None:
                tf = np.eye(4)
                tf[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                tf[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                m.apply_transform(tf)
            color = [0.76, 0.81, 0.87]
            if "tip" in file.name:
                color = [0.13, 0.16, 0.20]
            elif "mount" in file.name or "base" in file.name:
                color = [0.32, 0.39, 0.48]
            add(m, i, color)
    cube = trimesh.creation.box([0.065] * 3)
    # Colors follow the signed axes of the task's cube_multicolor.obj.
    palette = np.array(
        [
            [1, 0.81, 0.13],
            [0.18, 0.45, 1],
            [0.98, 0.99, 1],
            [0.12, 0.86, 0.49],
            [0.05, 0.85, 0.92],
            [1, 0.24, 0.18],
        ]
    )
    faces = np.argmax(cube.face_normals @ np.vstack([np.eye(3), -np.eye(3)]).T, axis=1)
    for i in (len(links), len(links) + 1):
        add(cube, i, palette[faces].repeat(3, axis=0))
    return np.vstack(vertices).astype("f4")


class Renderer:
    def __init__(self, urdf, links, width=640, height=480, supersample=2):
        self.size = width, height
        self.ctx = ctx = gl.create_context(standalone=True, backend="egl")
        size = (width * supersample, height * supersample)
        program = self.program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        data = mesh_data(urdf, links)
        self.vao = ctx.vertex_array(
            program, [(ctx.buffer(data), "3f 3f 3f 1f", "p", "n", "color", "joint")]
        )
        rgb, dep = ctx.texture(size, 3), ctx.depth_texture(size)
        dep.compare_func = ""
        dep.repeat_x = dep.repeat_y = False
        self.scene = ctx.framebuffer([rgb], dep)
        self.output = ctx.simple_framebuffer((width, height), components=3)
        post = ctx.program(
            vertex_shader="""#version 330
            out vec2 uv; void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
            gl_Position=vec4(uv*2.-1.,0.,1.);}""",
            fragment_shader=POST,
        )
        self.quad = ctx.vertex_array(post, [])
        post["rgb"] = 0
        post["dep"] = 1
        rgb.use(0)
        dep.use(1)
        self.count = len(links)
        program["count"] = self.count
        self.camera((0.38, 0.50, 0.99), (0, -0.121, 0.536), 0.334)

    def camera(self, direction, center, span):
        back = np.array(direction) / np.linalg.norm(direction)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        view = np.stack((right, up, back))
        self.program["view"].write(view.T.astype("f4").tobytes())
        self.program["center"] = tuple(center)
        w = span * self.size[0] / self.size[1]
        self.program["span"] = (w, span)
        self.program["target"] = (w * 0.365, span * 0.245)

    def draw(self, poses, scale):
        tf = np.tile(np.eye(4, dtype="f4"), (32, 1, 1))
        tf[: len(poses), :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
        tf[: len(poses), :3, 3] = poses[:, :3]
        tf[: self.count, :3, :3] *= scale[0]
        tf[self.count, :3, :3] *= scale[1]
        self.program["poses"].write(tf.transpose(0, 2, 1).tobytes())
        self.scene.use()
        self.ctx.enable(gl.DEPTH_TEST)
        self.scene.clear()
        self.vao.render()
        self.output.use()
        self.ctx.disable(gl.DEPTH_TEST)
        self.quad.render(vertices=3)
        return Image.frombytes(
            "RGB", self.size, self.output.read(components=3), "raw", "RGB", 0, -1
        )
