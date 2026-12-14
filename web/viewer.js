import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";

const W = 512,
    H = 512;
const canvas = document.getElementById("c");

const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    preserveDrawingBuffer: true,
});
renderer.setPixelRatio(1);
renderer.setSize(W, H, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x181820);

const camera = new THREE.PerspectiveCamera(45, W / H, 0.01, 500);
camera.position.set(2.6, 2.0, 3.4);

const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0);
controls.enableDamping = true;
controls.update();

// Pencahayaan: ambient + satu directional light
scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.5);
sun.position.set(3, 5, 4);
scene.add(sun);

function fitCameraToObject(obj) {
    const box = new THREE.Box3().setFromObject(obj);
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());

    obj.position.sub(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.1);
    const fov = THREE.MathUtils.degToRad(camera.fov);
    const dist = (maxDim / (2 * Math.tan(fov / 2))) * 1.75;

    camera.near = Math.max(0.01, dist / 100);
    camera.far = Math.max(200, dist * 20);
    camera.position.set(dist * 0.7, dist * 0.5, dist);
    camera.updateProjectionMatrix();

    controls.target.set(0, 0, 0);
    controls.update();
}

let mesh;
async function init() {
    let tex = null;
    try {
        tex = await new THREE.TextureLoader().loadAsync("./assets/apit.jpg");
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.flipY = true;
        tex.needsUpdate = true;
    } catch (err) {
        console.warn("Texture load warning:", err);
    }

    const mat = new THREE.MeshStandardMaterial({
        map: tex,
        color: tex ? 0xffffff : 0x88aaff,
        roughness: 0.7,
        metalness: 0.05,
        side: THREE.DoubleSide,
    });

    const obj = await new OBJLoader().loadAsync("./assets/mymodel.obj");
    obj.traverse((c) => {
        if (c.isMesh) {
            c.material = mat;
            if (!c.geometry.attributes.normal) {
                c.geometry.computeVertexNormals();
            }
        }
    });

    mesh = obj;
    scene.add(obj);
    fitCameraToObject(obj);
}

init().catch((e) => {
    console.error("Failed to load model:", e);
    document.getElementById("wrap").insertAdjacentHTML(
        "beforeend",
        `<p style="color:#f66">Error memuat model: ${e.message || e}. Pastikan server jalan dari folder <code>Module3</code> (<code>npx serve .</code>) lalu buka <code>http://localhost:3000/web/</code>.</p>`
    );
});

function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}
animate();

document.getElementById("wire").addEventListener("click", () => {
    mesh && mesh.traverse((c) => {
        if (c.isMesh) {
            c.material.wireframe = !c.material.wireframe;
        }
    });
});

document.getElementById("export").addEventListener("click", () => {
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const px = new Uint8Array(W * H * 4);
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);

    const body = new Uint8Array(W * H * 3);
    for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
            const s = ((H - 1 - y) * W + x) * 4;
            const d = (y * W + x) * 3;
            body[d] = px[s];
            body[d + 1] = px[s + 1];
            body[d + 2] = px[s + 2];
        }
    }

    const header = new TextEncoder().encode(`P6\n${W} ${H}\n255\n`);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([header, body]));
    a.download = "mymodel_three.ppm";
    a.click();
});