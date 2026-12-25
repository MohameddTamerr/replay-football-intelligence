import { Quaternion, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clone } from 'three/addons/utils/SkeletonUtils.js';

const boneNames = {
  pelvis: 'torso_lean_rad',
  thigh_l: 'left_hip_rad', thigh_r: 'right_hip_rad',
  calf_l: 'left_knee_rad', calf_r: 'right_knee_rad',
  foot_l: 'left_ankle_rad', foot_r: 'right_ankle_rad',
  upperarm_l: 'left_shoulder_rad', upperarm_r: 'right_shoulder_rad',
  lowerarm_l: 'left_elbow_rad', lowerarm_r: 'right_elbow_rad',
  spine_01: 'spine_rad', spine_02: 'spine_rad', spine_03: 'spine_rad',
};

export function loadFootballAvatars() {
  return new GLTFLoader().loadAsync('/assets/football-player.glb').then(({ scene }) => {
    const kits = new Map();
    return function createAvatar(team) {
      if (!kits.has(team)) kits.set(team, new Map());
      const materials = kits.get(team);
      const model = clone(scene);
      // The GLB faces +Z. Tracked groups use -Z as their forward axis.
      model.rotation.y = Math.PI;
      model.updateMatrixWorld(true);
      const bones = [];
      const draws = [];
      const contacts = [];
      const toes = {};
      const skeletons = new Set();
      let sharedSkeleton;
      model.traverse(node => {
        if (node.isBone && node.name === 'ball_l') toes.left = node;
        if (node.isBone && node.name === 'ball_r') toes.right = node;
        if (node.isBone && node.name in boneNames) {
          const inverseRestWorld = node.getWorldQuaternion(new Quaternion()).invert();
          bones.push({
            node, key: boneNames[node.name], rest: node.quaternion.clone(),
            axis: new Vector3(1, 0, 0).applyQuaternion(inverseRestWorld),
            foot: node.name === 'foot_l' ? 'left' : node.name === 'foot_r' ? 'right' : null,
            position: node.position.clone(),
            forward: new Vector3(0, 0, 1).applyQuaternion(node.parent.getWorldQuaternion(new Quaternion()).invert()),
          });
        }
        if (!node.isSkinnedMesh) return;
        // SkeletonUtils creates one detached skeleton per mesh. The GLB's meshes
        // with the same bone order can share the player's GPU bone palette.
        sharedSkeleton ??= node.skeleton;
        if (node.skeleton.bones.length === sharedSkeleton.bones.length &&
            node.skeleton.bones.every((bone, i) => bone === sharedSkeleton.bones[i])) {
          node.skeleton = sharedSkeleton;
        }
        skeletons.add(node.skeleton);
        node.userData.riggedMesh = true;
        // Bind-pose culling volumes can miss a limb after procedural posing.
        node.frustumCulled = false;
        const source = node.material;
        if (!materials.has(source)) {
          const observed = source.clone();
          if (source.name === 'Mat_Kit_Teal') {
            if (team === 'TEAM_B') observed.color.setHex(0xe3432e);
            if (team !== 'TEAM_A' && team !== 'TEAM_B') observed.color.setHex(0xe7bd46);
          }
          const inferred = observed.clone();
          inferred.transparent = true;
          inferred.opacity = .35;
          materials.set(source, { observed, inferred });
        }
        draws.push({ node, ...materials.get(source) });
        if (!node.name.startsWith('Player_Boots') && !node.parent.name.startsWith('Player_Boots')) return;
        // Keep the lowest vertex in each small patch of the sole for posed contact.
        const positions = node.geometry.getAttribute('position');
        const patches = new Map();
        for (let index = 0; index < positions.count; index++) {
          const key = `${Math.floor(positions.getX(index) / .05)}:${Math.floor(positions.getZ(index) / .05)}`;
          const y = positions.getY(index);
          if (!patches.has(key) || y < patches.get(key).y) patches.set(key, { index, y });
        }
        contacts.push({ node, indices: [...patches.values()].map(({ index }) => index) });
      });
      const turn = new Quaternion();
      const vertex = new Vector3();
      const world = new Vector3();
      return {
        root: model,
        footPosition(side, target) {
          return toes[side]?.getWorldPosition(target) ?? null;
        },
        dispose() {
          skeletons.forEach(skeleton => skeleton.dispose());
        },
        applyPose(pose, inferred) {
          for (const { node, key, rest, axis, foot, position, forward } of bones) {
            node.quaternion.copy(rest).multiply(turn.setFromAxisAngle(axis, pose[key] ?? 0));
            if (foot) node.position.copy(position).addScaledVector(forward, pose[`${foot}_foot_offset_z_m`]);
          }
          for (const { node, observed, inferred: faded } of draws) node.material = inferred ? faded : observed;
          model.position.y = 0;
          model.parent.updateWorldMatrix(true, false);
          // SkinnedMesh refreshes its attached bind inverse in updateMatrixWorld.
          model.updateMatrixWorld(true);
          let lowest = Infinity;
          let plant = Infinity;
          for (const { node, indices } of contacts) {
            const positions = node.geometry.getAttribute('position');
            for (const index of indices) {
              node.getVertexPosition(index, vertex).applyMatrix4(node.matrixWorld);
              lowest = Math.min(lowest, vertex.y);
              if (pose.plantSide && (positions.getX(index) > 0) === (pose.plantSide === 'left')) {
                plant = Math.min(plant, vertex.y);
              }
            }
          }
          if (Number.isFinite(lowest)) {
            const contact = Number.isFinite(plant) ? Math.min(plant, lowest + .025) : lowest;
            model.position.y = model.parent.getWorldPosition(world).y - contact + .005;
            model.updateMatrixWorld(true);
          }
        },
      };
    };
  });
}
