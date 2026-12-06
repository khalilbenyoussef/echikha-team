// A simple concept model of the underwater vehicle, built from basic shapes. Click a part to read about it.
import * as THREE from "https://unpkg.com/three@0.160.0/build/three.module.js";

let started = false;

export function show(host, list, me) {
  if (started) return;
  started = true;
  const money = (v) => `${v.toLocaleString()} ${me.currency}`;
  const cards = {};
  const text = (tag, value, cls) => Object.assign(document.createElement(tag), { textContent: value, className: cls || "" });
  list.replaceChildren(text("h2", "Underwater vehicle (concept)"), text("p", "Drag to turn, click a part. Costs are assumptions.", "small muted"));
  for (const c of me.components) {
    const card = text("div", "", "card item");
    card.append(text("strong", c.name), text("div", c.role, "muted"), text("div", money(c.cost)));
    card.onclick = () => highlight(c.id);
    cards[c.id] = card;
    list.append(card);
  }
  list.append(text("p", "Total parts: " + money(me.components.reduce((a, c) => a + c.cost, 0))));

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0, 2.2, 8);
  camera.lookAt(0, 0, 0);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  host.append(renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xcfeaff, 0x0a2233, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(3, 5, 4);
  scene.add(sun);
  const robot = new THREE.Group();
  scene.add(robot);
  const parts = [];
  const add = (id, geometry, colour, x, y, z, rz = 0, rx = 0, opacity = 1, ry = 0) => {
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: colour, roughness: 0.5, metalness: 0.2, transparent: opacity < 1, opacity }));
    mesh.position.set(x, y, z);
    mesh.rotation.set(rx, ry, rz);
    mesh.userData = { id, colour };
    robot.add(mesh);
    parts.push(mesh);
    return mesh;
  };
  add("hull", new THREE.CapsuleGeometry(0.62, 2.2, 8, 24), 0xf2b705, 0, 0, 0, Math.PI / 2, 0, 0.55);
  for (const z of [-0.95, 0.95]) add("hull", new THREE.BoxGeometry(2.8, 0.08, 0.08), 0x4b5d6b, 0, -0.75, z);
  for (const x of [-1, 1]) for (const z of [-1, 1]) {
    add("thrusters", new THREE.CylinderGeometry(0.23, 0.23, 0.42, 24, 1, true), 0x23333f, x * 1.1, -0.15, z * 0.92, Math.PI / 2).material.side = THREE.DoubleSide;
    add("thrusters", new THREE.TorusGeometry(0.23, 0.035, 10, 28), 0x4b5d6b, x * 1.1 - 0.21, -0.15, z * 0.92, 0, 0, 1, Math.PI / 2);
    for (const angle of [0, Math.PI / 3, -Math.PI / 3])
      add("thrusters", new THREE.BoxGeometry(0.03, 0.4, 0.07), 0x8fa3b3, x * 1.1, -0.15, z * 0.92, 0, angle);
    add("hull", new THREE.BoxGeometry(0.1, 0.07, 0.34), 0x4b5d6b, x * 1.1, -0.15, z * 0.65);
    add("hull", new THREE.BoxGeometry(0.07, 0.4, 0.07), 0x4b5d6b, x * 1.1, -0.55, z * 0.93);
  }
  add("computer", new THREE.BoxGeometry(0.62, 0.22, 0.5), 0x1f9d55, 0.35, 0.08, 0);
  add("battery", new THREE.BoxGeometry(0.9, 0.3, 0.55), 0x3b6fd4, -0.55, -0.18, 0);
  add("depth", new THREE.BoxGeometry(0.28, 0.16, 0.28), 0xd9534f, 0.95, -0.25, 0);
  add("camera", new THREE.SphereGeometry(0.36, 24, 16), 0x9fd8ff, 1.75, 0, 0, 0, 0, 0.6);
  add("camera", new THREE.CylinderGeometry(0.13, 0.13, 0.25, 16), 0x111111, 1.72, 0, 0, Math.PI / 2);
  for (const z of [-0.55, 0.55]) add("lights", new THREE.CylinderGeometry(0.13, 0.17, 0.25, 16), 0xfff3b0, 1.5, 0.38, z, Math.PI / 2);
  add("gps", new THREE.CylinderGeometry(0.03, 0.03, 0.9, 10), 0xcfd8df, -0.9, 0.95, 0);
  add("gps", new THREE.CylinderGeometry(0.2, 0.2, 0.09, 20), 0xffffff, -0.9, 1.45, 0);

  function highlight(id) {
    for (const p of parts) p.material.emissive.set(p.userData.id === id ? 0x886600 : 0x000000);
    for (const [key, card] of Object.entries(cards)) card.classList.toggle("on", key === id);
    cards[id]?.scrollIntoView({ block: "nearest" });
  }

  let drag = null, moved = 0, spin = 0.0025;
  const canvas = renderer.domElement;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; moved = 0; spin = 0; });
  window.addEventListener("pointerup", () => (drag = null));
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    robot.rotation.y += (e.clientX - drag[0]) * 0.008;
    robot.rotation.x += (e.clientY - drag[1]) * 0.005;
    moved += Math.abs(e.clientX - drag[0]) + Math.abs(e.clientY - drag[1]);
    drag = [e.clientX, e.clientY];
  });
  canvas.addEventListener("click", (e) => {
    if (moved > 6) return;
    const box = canvas.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, -((e.clientY - box.top) / box.height) * 2 + 1), camera);
    const hits = ray.intersectObjects(parts);
    const inner = hits.find((h) => h.object.userData.id !== "hull");     // the hull is see-through: prefer what is inside
    if (hits.length) highlight((inner || hits[0]).object.userData.id);
  });
  const resize = () => {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(host);
  resize();
  renderer.setAnimationLoop(() => { robot.rotation.y += spin; renderer.render(scene, camera); });
}
