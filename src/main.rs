use bevy::asset::RenderAssetUsages;
use bevy::mesh::Indices;
use bevy::window::{CursorGrabMode, PrimaryWindow};
use bevy::{input::mouse::MouseMotion, prelude::*, render::render_resource::PrimitiveTopology};
use bevy_solari::{SolariPlugins, prelude::RaytracingMesh3d};
use std::collections::HashMap;
use std::sync::Arc;

pub const CHUNK_SIZE: u32 = 16;
pub const CHUNK_VOLUME: usize = (CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE) as usize;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(SolariPlugins)
        .init_resource::<map_core::VoxelWorld>()
        .add_systems(Startup, (game_logic::setup, game_logic::generate_world))
        .add_systems(
            Update,
            (game_logic::player_move, game_logic::player_interact),
        )
        .run();
}

// ==========================================
// Module 1. Map
// ==========================================
pub mod map_core {
    use super::*;

    #[derive(Clone, PartialEq, Eq, Hash)]
    pub enum SvdagNode {
        Leaf(u8),
        Branch(Arc<[SvdagNode; 8]>),
    }

    impl SvdagNode {
        pub fn get(&self, x: u32, y: u32, z: u32, size: u32) -> u8 {
            match self {
                SvdagNode::Leaf(val) => *val,
                SvdagNode::Branch(children) => {
                    let half = size / 2;
                    let cx = if x >= half { 1 } else { 0 };
                    let cy = if y >= half { 1 } else { 0 };
                    let cz = if z >= half { 1 } else { 0 };
                    let idx = cx | (cy << 1) | (cz << 2);
                    children[idx as usize].get(x % half, y % half, z % half, half)
                }
            }
        }

        pub fn set(&self, x: u32, y: u32, z: u32, size: u32, val: u8) -> Self {
            if size == 1 {
                return SvdagNode::Leaf(val);
            }
            let half = size / 2;
            let cx = if x >= half { 1 } else { 0 };
            let cy = if y >= half { 1 } else { 0 };
            let cz = if z >= half { 1 } else { 0 };
            let target_idx = (cx | (cy << 1) | (cz << 2)) as usize;

            let mut new_children = match self {
                SvdagNode::Leaf(v) => [
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                    SvdagNode::Leaf(*v),
                ],
                SvdagNode::Branch(children) => (**children).clone(),
            };

            new_children[target_idx] =
                new_children[target_idx].set(x % half, y % half, z % half, half, val);

            let mut all_same = true;
            let mut first_val = None;
            for child in &new_children {
                if let SvdagNode::Leaf(v) = child {
                    if first_val.is_none() {
                        first_val = Some(*v);
                    } else if first_val != Some(*v) {
                        all_same = false;
                        break;
                    }
                } else {
                    all_same = false;
                    break;
                }
            }
            if all_same {
                SvdagNode::Leaf(first_val.unwrap_or(0))
            } else {
                SvdagNode::Branch(Arc::new(new_children))
            }
        }

        pub fn from_array(arr: &[u8], x: u32, y: u32, z: u32, size: u32, stride: u32) -> Self {
            if size == 1 {
                let idx = x + z * stride + y * stride * stride;
                return SvdagNode::Leaf(arr[idx as usize]);
            }
            let half = size / 2;
            let mut children = [
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
                SvdagNode::Leaf(0),
            ];
            let mut all_same = true;
            let mut first_val = None;
            for cy in 0..2 {
                for cz in 0..2 {
                    for cx in 0..2 {
                        let child = Self::from_array(
                            arr,
                            x + cx * half,
                            y + cy * half,
                            z + cz * half,
                            half,
                            stride,
                        );
                        let idx = cx | (cy << 1) | (cz << 2);
                        if let SvdagNode::Leaf(v) = &child {
                            if first_val.is_none() {
                                first_val = Some(*v);
                            } else if first_val != Some(*v) {
                                all_same = false;
                            }
                        } else {
                            all_same = false;
                        }
                        children[idx as usize] = child;
                    }
                }
            }
            if all_same {
                SvdagNode::Leaf(first_val.unwrap_or(0))
            } else {
                SvdagNode::Branch(Arc::new(children))
            }
        }
    }

    #[derive(Resource, Default)]
    pub struct VoxelWorld {
        pub chunks: HashMap<IVec3, SvdagNode>,
    }

    pub fn voxel_idx(x: u32, y: u32, z: u32) -> usize {
        (x + z * CHUNK_SIZE + y * CHUNK_SIZE * CHUNK_SIZE) as usize
    }

    pub fn generate_chunk_mesh(chunk_pos: IVec3, world: &VoxelWorld) -> Mesh {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let blocks = world.chunks.get(&chunk_pos).unwrap();

        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let mut x = [0i32; 3];
            for slice in -1..CHUNK_SIZE as i32 {
                let mut mask = [0i32; (CHUNK_SIZE * CHUNK_SIZE) as usize];
                for i in 0..CHUNK_SIZE as i32 {
                    for j in 0..CHUNK_SIZE as i32 {
                        x[u] = j;
                        x[v] = i;
                        let block_current = if slice >= 0 {
                            x[axis] = slice;
                            blocks.get(x[0] as u32, x[1] as u32, x[2] as u32, CHUNK_SIZE)
                        } else {
                            0
                        };
                        let block_next = if slice < (CHUNK_SIZE as i32) - 1 {
                            x[axis] = slice + 1;
                            blocks.get(x[0] as u32, x[1] as u32, x[2] as u32, CHUNK_SIZE)
                        } else {
                            0
                        };

                        let mask_idx = (i * (CHUNK_SIZE as i32) + j) as usize;
                        if block_current != 0 && block_next == 0 {
                            mask[mask_idx] = block_current as i32;
                        } else if block_current == 0 && block_next != 0 {
                            mask[mask_idx] = -(block_next as i32);
                        }
                    }
                }

                let mut i = 0;
                while i < CHUNK_SIZE as i32 {
                    let mut j = 0;
                    while j < CHUNK_SIZE as i32 {
                        let mask_idx = (i * (CHUNK_SIZE as i32) + j) as usize;
                        let mat = mask[mask_idx];
                        if mat != 0 {
                            let mut w = 1;
                            while j + w < CHUNK_SIZE as i32 && mask[mask_idx + w as usize] == mat {
                                w += 1;
                            }
                            let mut h = 1;
                            'outer: while i + h < CHUNK_SIZE as i32 {
                                for k in 0..w {
                                    if mask[mask_idx + (h * (CHUNK_SIZE as i32) + k) as usize]
                                        != mat
                                    {
                                        break 'outer;
                                    }
                                }
                                h += 1;
                            }

                            for dy in 0..h {
                                for dx in 0..w {
                                    mask[mask_idx + (dy * (CHUNK_SIZE as i32) + dx) as usize] = 0;
                                }
                            }
                            x[u] = j;
                            x[v] = i;
                            x[axis] = slice + 1;
                            let mut du = [0i32; 3];
                            let mut dv = [0i32; 3];
                            du[u] = w;
                            dv[v] = h;

                            let is_pos = mat > 0;
                            let color = match mat.abs() as u8 {
                                1 => [0.2, 0.7, 0.2, 1.0],
                                _ => [0.4, 0.3, 0.1, 1.0],
                            };
                            let v0 = [x[0] as f32, x[1] as f32, x[2] as f32];
                            let v1 = [
                                v0[0] + du[0] as f32,
                                v0[1] + du[1] as f32,
                                v0[2] + du[2] as f32,
                            ];
                            let v2 = [
                                v0[0] + du[0] as f32 + dv[0] as f32,
                                v0[1] + du[1] as f32 + dv[1] as f32,
                                v0[2] + du[2] as f32 + dv[2] as f32,
                            ];
                            let v3 = [
                                v0[0] + dv[0] as f32,
                                v0[1] + dv[1] as f32,
                                v0[2] + dv[2] as f32,
                            ];

                            let mut normal = [0.0; 3];
                            normal[axis] = if is_pos { 1.0 } else { -1.0 };
                            let start = positions.len() as u32;

                            positions.extend_from_slice(&[v0, v1, v2, v3]);
                            for _ in 0..4 {
                                normals.push(normal);
                                colors.push(color);
                            }
                            uvs.extend_from_slice(&[
                                [0.0, 0.0],
                                [w as f32, 0.0],
                                [w as f32, h as f32],
                                [0.0, h as f32],
                            ]);

                            if is_pos {
                                indices.extend_from_slice(&[
                                    start,
                                    start + 1,
                                    start + 2,
                                    start,
                                    start + 2,
                                    start + 3,
                                ]);
                            } else {
                                indices.extend_from_slice(&[
                                    start,
                                    start + 2,
                                    start + 1,
                                    start,
                                    start + 3,
                                    start + 2,
                                ]);
                            }
                            j += w;
                        } else {
                            j += 1;
                        }
                    }
                    i += 1;
                }
            }
        }

        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_indices(Indices::U32(indices));

        mesh
    }
}

// ==========================================
// Module 2. Game logic
// ==========================================
pub mod game_logic {
    use bevy::camera::CameraMainTextureUsages;
    use bevy::render::render_resource::TextureUsages;
    use bevy::window::CursorOptions;
    use bevy_solari::prelude::SolariLighting;

    use super::map_core::*;
    use super::*;

    #[derive(Component)]
    pub struct Player;

    #[derive(Component)]
    pub struct Chunk {
        pub position: IVec3,
    }

    pub fn setup(
        mut commands: Commands,
        mut q_cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
    ) {
        if let Ok(mut cursor_options) = q_cursor.single_mut() {
            // Прямой доступ к полям компонента
            cursor_options.grab_mode = CursorGrabMode::Locked;
            cursor_options.visible = false;
        }

        commands.spawn((
            Camera3d::default(),
            Camera {
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            Transform::from_xyz(8.0, 18.0, 8.0).looking_at(Vec3::new(8.0, 0.0, 8.0), Vec3::NEG_Z),
            Player,
            CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
            Msaa::Off,
            SolariLighting::default(),
        ));

        commands.spawn((
            DirectionalLight {
                illuminance: 10000.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_xyz(4.0, 8.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }

    pub fn generate_world(
        mut commands: Commands,
        mut world: ResMut<VoxelWorld>,
        mut meshes: ResMut<Assets<Mesh>>,
        mut materials: ResMut<Assets<StandardMaterial>>,
    ) {
        let material = materials.add(StandardMaterial {
            base_color: Color::linear_rgb(0.8, 0.6, 0.4),
            perceptual_roughness: 0.7,
            metallic: 0.1,
            ..default()
        });

        for cx in -2..=2 {
            for cz in -2..=2 {
                let chunk_pos = IVec3::new(cx, 0, cz);
                let mut temp_blocks = vec![0; CHUNK_VOLUME];

                for x in 0..CHUNK_SIZE {
                    for z in 0..CHUNK_SIZE {
                        let world_x = (cx * CHUNK_SIZE as i32 + x as i32) as f32;
                        let world_z = (cz * CHUNK_SIZE as i32 + z as i32) as f32;
                        let height =
                            4 + ((world_x * 0.2).sin() * 2.0 + (world_z * 0.2).cos() * 2.0) as i32;

                        for y in 0..CHUNK_SIZE {
                            if (y as i32) < height {
                                temp_blocks[voxel_idx(x, y, z)] =
                                    if (y as i32) == height - 1 { 1 } else { 2 };
                            }
                        }
                    }
                }

                let dag_root = SvdagNode::from_array(&temp_blocks, 0, 0, 0, CHUNK_SIZE, CHUNK_SIZE);
                world.chunks.insert(chunk_pos, dag_root.clone());

                let mesh = generate_chunk_mesh(chunk_pos, &world);
                let mesh_handle = meshes.add(mesh);

                commands.spawn((
                    Mesh3d(mesh_handle.clone()),
                    MeshMaterial3d::<StandardMaterial>(material.clone()),
                    // RaytracingMesh3d(mesh_handle.clone()),
                    Transform::from_translation(chunk_pos.as_vec3() * CHUNK_SIZE as f32),
                    Visibility::default(),
                    InheritedVisibility::default(),
                    Chunk {
                        position: chunk_pos,
                    },
                ));
            }
        }
    }

    pub fn player_move(
        keyboard: Res<ButtonInput<KeyCode>>,
        mut mouse_motion: MessageReader<MouseMotion>,
        mut query: Query<&mut Transform, With<Player>>,
        time: Res<Time>,
    ) {
        let mut transform = match query.single_mut() {
            Ok(t) => t,
            Err(_) => return,
        };

        for ev in mouse_motion.read() {
            let yaw = -ev.delta.x * 0.002;
            let pitch = -ev.delta.y * 0.002;
            transform.rotate_y(yaw);
            transform.rotate_local_x(pitch);
        }

        let mut dir = Vec3::ZERO;
        let forward = transform.forward();
        let right = transform.right();

        if keyboard.pressed(KeyCode::KeyW) {
            dir += forward.as_vec3();
        }
        if keyboard.pressed(KeyCode::KeyS) {
            dir -= forward.as_vec3();
        }
        if keyboard.pressed(KeyCode::KeyA) {
            dir -= right.as_vec3();
        }
        if keyboard.pressed(KeyCode::KeyD) {
            dir += right.as_vec3();
        }

        if dir.length_squared() > 0.0 {
            let speed = 15.0;
            transform.translation += dir.normalize() * speed * time.delta_secs();
        }
    }

    pub fn player_interact(
        mouse: Res<ButtonInput<MouseButton>>,
        player_query: Query<&Transform, With<Player>>,
        mut world: ResMut<VoxelWorld>,
        mut chunk_queries: Query<(&Chunk, &mut Mesh3d, &mut RaytracingMesh3d)>,
        mut meshes: ResMut<Assets<Mesh>>,
    ) {
        let break_block = mouse.just_pressed(MouseButton::Left);
        let place_block = mouse.just_pressed(MouseButton::Right);

        if !break_block && !place_block {
            return;
        }

        let transform = match player_query.single() {
            Ok(t) => t,
            Err(_) => return,
        };

        let mut pos = transform.translation;
        let dir = transform.forward().as_vec3();

        for _ in 0..60 {
            pos += dir * 0.1;
            let voxel_pos = pos.floor().as_ivec3();
            let chunk_pos = voxel_pos.div_euclid(IVec3::splat(CHUNK_SIZE as i32));
            let local_pos = voxel_pos.rem_euclid(IVec3::splat(CHUNK_SIZE as i32));

            if let Some(chunk_data) = world.chunks.get(&chunk_pos) {
                let current_voxel = chunk_data.get(
                    local_pos.x as u32,
                    local_pos.y as u32,
                    local_pos.z as u32,
                    CHUNK_SIZE,
                );

                if current_voxel != 0 {
                    let mut remesh_target = None;

                    if break_block {
                        let new_dag = chunk_data.set(
                            local_pos.x as u32,
                            local_pos.y as u32,
                            local_pos.z as u32,
                            CHUNK_SIZE,
                            0,
                        );
                        world.chunks.insert(chunk_pos, new_dag);
                        remesh_target = Some(chunk_pos);
                    } else if place_block {
                        let prev_pos = (pos - dir * 0.1).floor().as_ivec3();
                        let prev_chunk = prev_pos.div_euclid(IVec3::splat(CHUNK_SIZE as i32));
                        let prev_local = prev_pos.rem_euclid(IVec3::splat(CHUNK_SIZE as i32));

                        if let Some(pc_data) = world.chunks.get(&prev_chunk) {
                            let new_dag = pc_data.set(
                                prev_local.x as u32,
                                prev_local.y as u32,
                                prev_local.z as u32,
                                CHUNK_SIZE,
                                2,
                            );
                            world.chunks.insert(prev_chunk, new_dag);
                            remesh_target = Some(prev_chunk);
                        }
                    }

                    if let Some(target_pos) = remesh_target {
                        for (chunk, mut mesh3d, mut rt_mesh) in chunk_queries.iter_mut() {
                            if chunk.position == target_pos {
                                let new_mesh = meshes.add(generate_chunk_mesh(target_pos, &world));
                                mesh3d.0 = new_mesh.clone();
                                rt_mesh.0 = new_mesh;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
}
