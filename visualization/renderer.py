"""
Loop de renderização principal da simulação Esfera de Dyson + GR.

Orquestra:
1. Motor de física N-body (REBOUND) — avança órbitas
2. Motor GR — distorção da grade, dilatação temporal, lensing
3. Motor visual (Open3D) — renderiza tudo

Suporta toggle entre métricas Schwarzschild/Kerr via tecla 'M'.
"""

import numpy as np
import open3d as o3d
import time as time_module
from typing import Optional

from physics.constants import SimConfig
from physics.gr_engine import GREngine
from physics.nbody_engine import NBodyEngine
from visualization.scene import DysonScene


class DysonSimRenderer:
    """Renderizador principal da simulação."""
    
    def __init__(self, config: SimConfig):
        self.config = config
        
        # ── Motores de Física ──
        self.gr = GREngine(
            mass=config.mass,
            metric_type=config.metric,
            spin=config.spin,
        )
        
        self.nbody = NBodyEngine(
            central_mass=1.0,  # Em unidades REBOUND
            num_satellites=config.nbody_satellites if config.use_nbody else config.num_satellites,
            shell_radius=config.shell_radius,
            shell_jitter=config.shell_jitter,
            dt=config.nbody_dt,
        )
        
        # ── Cena ──
        self.scene = DysonScene(config, self.gr)
        
        # ── Estado ──
        self._frame_count = 0
        self._running = True
        self._current_metric = config.metric
        self._current_spin = config.spin
        self._show_hud = True
        
        # ── Visualizer ──
        self.vis: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
    
    def run(self):
        """Inicia a simulação e o loop de renderização."""
        print("=" * 60)
        print("🌌 ESFERA DE DYSON — Simulação com Relatividade Geral")
        print("=" * 60)
        print(f"  Métrica: {self.config.metric}")
        if self.config.metric == "Kerr":
            print(f"  Spin (a): {self.config.spin}")
        print(f"  Massa (geom): {self.config.mass}")
        print(f"  Raio de Schwarzschild: {self.gr.r_s:.2f}")
        print(f"  Raio da esfera: {self.config.shell_radius}")
        print(f"  Satélites (N-body): {self.config.nbody_satellites}")
        print(f"  Satélites (visual): {self.config.num_satellites}")
        print("=" * 60)
        print()
        print("  ⌨️  CONTROLES:")
        print("  ─────────────")
        print("  [M] — Alternar Schwarzschild ↔ Kerr")
        print("  [G] — Toggle grade de espaço-tempo")
        print("  [L] — Toggle lensing gravitacional")
        print("  [H] — Toggle horizonte de eventos")
        print("  [T] — Toggle geodésica")
        print("  [R] — Toggle cores de redshift")
        print("  [+/-] — Aumentar/diminuir warp")
        print("  [ESC/Q] — Sair")
        print()
        
        # Cria janela Open3D com callbacks de teclado
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(
            window_name=self.config.window_title,
            width=self.config.window_width,
            height=self.config.window_height,
        )
        
        # Registra callbacks de teclado
        self._register_key_callbacks()
        
        # Constrói cena
        print("🔨 Construindo cena...")
        geometries = self.scene.build_all()
        
        # Constrói enxame com posições iniciais do N-body
        initial_positions = self.nbody.get_positions()
        swarm = self.scene.build_swarm(initial_positions)
        geometries.append(swarm)
        
        # Adiciona todas as geometrias ao visualizer
        for geom in geometries:
            self.vis.add_geometry(geom)
        
        # Configura câmera
        ctr = self.vis.get_view_control()
        ctr.set_zoom(0.5)
        ctr.set_front([0.5, 0.3, -1.0])
        ctr.set_up([0, 1, 0])
        ctr.set_lookat([0, 0, 0])
        
        # Configura rendering
        opt = self.vis.get_render_option()
        opt.background_color = np.array([0.02, 0.02, 0.05])  # Quase preto (espaço)
        opt.point_size = 2.0
        opt.line_width = 1.0
        
        print("🎬 Simulação iniciada! Feche a janela ou pressione Q/ESC para sair.")
        print()
        
        # ── Loop Principal ──
        self._animation_loop()
        
        self.vis.destroy_window()
        print("\n✅ Simulação encerrada.")
    
    def _animation_loop(self):
        """Loop principal de animação."""
        last_time = time_module.time()
        fps_counter = 0
        fps_timer = 0.0
        
        while self._running:
            current_time = time_module.time()
            dt = current_time - last_time
            last_time = current_time
            
            # FPS tracking
            fps_counter += 1
            fps_timer += dt
            if fps_timer >= 2.0:
                fps = fps_counter / fps_timer
                print(f"\r  📊 FPS: {fps:.1f} | Frame: {self._frame_count} | "
                      f"Métrica: {self._current_metric} | "
                      f"t_sim: {self.nbody.get_current_time():.2f}", end="", flush=True)
                fps_counter = 0
                fps_timer = 0.0
            
            # 1. Avança física N-body
            self.nbody.step(dt=self.config.animation_dt)
            
            # 2. Obtém novas posições
            new_positions = self.nbody.get_positions()
            
            # 3. Atualiza enxame (posições + cores)
            self.scene.update_swarm(new_positions)
            self.vis.update_geometry(self.scene.swarm)
            
            # 4. Atualiza grade de espaço-tempo (a cada N frames para performance)
            if self._frame_count % 3 == 0 and self.config.show_spacetime_grid:
                self.scene.update_spacetime_grid()
                self.vis.update_geometry(self.scene.spacetime_grid)
            
            # 5. Atualiza lensing (a cada N frames)
            if self._frame_count % 5 == 0 and self.config.show_lensing:
                self.scene.update_lensing()
                self.vis.update_geometry(self.scene.background_stars)
            
            # 6. Rotação suave da estrela (glow)
            if self.scene.glow:
                angle = self.config.rotation_speed
                R = self.scene.glow.get_rotation_matrix_from_xyz((0, angle, 0))
                self.scene.glow.rotate(R, center=(0, 0, 0))
                self.vis.update_geometry(self.scene.glow)
            
            # 7. Rotação dos anéis
            for ring in self.scene.rings:
                R = ring.get_rotation_matrix_from_xyz((0, self.config.rotation_speed * 0.5, 0))
                ring.rotate(R, center=(0, 0, 0))
                self.vis.update_geometry(ring)
            
            # Poll e render
            if not self.vis.poll_events():
                self._running = False
                break
            self.vis.update_renderer()
            
            self._frame_count += 1
            
            # Controle de framerate
            time_module.sleep(max(0, 0.008 - dt))  # ~120 FPS max
    
    def _register_key_callbacks(self):
        """Registra callbacks de teclado para controles interativos."""
        
        # M — Toggle métrica Schwarzschild ↔ Kerr
        def toggle_metric(vis):
            if self._current_metric == "Schwarzschild":
                self._current_metric = "Kerr"
                self._current_spin = 0.5  # Spin moderado
            else:
                self._current_metric = "Schwarzschild"
                self._current_spin = 0.0
            
            self.config.metric = self._current_metric
            self.config.spin = self._current_spin
            self.gr.set_metric(self._current_metric, self._current_spin)
            
            # Reconstrói elementos dependentes da métrica
            self.scene.rebuild_for_metric_change()
            
            # Atualiza geometrias no visualizer
            for geom in self.scene.get_all_geometries():
                vis.update_geometry(geom)
            
            print(f"\n  🔄 Métrica: {self._current_metric}" + 
                  (f" (a={self._current_spin})" if self._current_metric == "Kerr" else ""))
            return False
        
        # G — Toggle grade de espaço-tempo
        def toggle_grid(vis):
            self.config.show_spacetime_grid = not self.config.show_spacetime_grid
            if self.scene.spacetime_grid:
                if self.config.show_spacetime_grid:
                    # Re-mostra: recoloca pontos originais com warp
                    self.scene.update_spacetime_grid()
                else:
                    # Esconde: move pontos para fora da visão
                    far_points = np.ones_like(np.asarray(self.scene.spacetime_grid.points)) * 1e6
                    self.scene.spacetime_grid.points = o3d.utility.Vector3dVector(far_points)
                vis.update_geometry(self.scene.spacetime_grid)
            print(f"\n  {'✅' if self.config.show_spacetime_grid else '❌'} Grade de espaço-tempo")
            return False
        
        # L — Toggle lensing
        def toggle_lensing(vis):
            self.config.show_lensing = not self.config.show_lensing
            if self.scene.background_stars:
                if self.config.show_lensing:
                    self.scene.update_lensing()
                else:
                    # Restaura posições originais
                    self.scene.background_stars.points = o3d.utility.Vector3dVector(
                        self.scene._bg_star_original_points
                    )
                vis.update_geometry(self.scene.background_stars)
            print(f"\n  {'✅' if self.config.show_lensing else '❌'} Lensing gravitacional")
            return False
        
        # H — Toggle horizonte de eventos
        def toggle_horizon(vis):
            self.config.show_event_horizon = not self.config.show_event_horizon
            if self.scene.event_horizon:
                if self.config.show_event_horizon:
                    r_h = self.gr.get_event_horizon_radius()
                    new_h = o3d.geometry.TriangleMesh.create_sphere(radius=r_h, resolution=30)
                    self.scene.event_horizon.vertices = new_h.vertices
                    self.scene.event_horizon.triangles = new_h.triangles
                    self.scene.event_horizon.compute_vertex_normals()
                    self.scene.event_horizon.paint_uniform_color([0.05, 0.05, 0.05])
                else:
                    # Encolhe para invisível
                    tiny = o3d.geometry.TriangleMesh.create_sphere(radius=0.001)
                    self.scene.event_horizon.vertices = tiny.vertices
                    self.scene.event_horizon.triangles = tiny.triangles
                vis.update_geometry(self.scene.event_horizon)
            print(f"\n  {'✅' if self.config.show_event_horizon else '❌'} Horizonte de eventos")
            return False
        
        # T — Toggle geodésica
        def toggle_geodesic(vis):
            self.config.show_geodesic = not self.config.show_geodesic
            if self.scene.geodesic_line:
                if self.config.show_geodesic:
                    self.scene._rebuild_geodesic()
                else:
                    far_pts = np.ones((2, 3)) * 1e6
                    self.scene.geodesic_line.points = o3d.utility.Vector3dVector(far_pts)
                    self.scene.geodesic_line.lines = o3d.utility.Vector2iVector([[0, 1]])
                vis.update_geometry(self.scene.geodesic_line)
            print(f"\n  {'✅' if self.config.show_geodesic else '❌'} Trajetória geodésica")
            return False
        
        # R — Toggle cores de redshift
        def toggle_redshift(vis):
            self.config.show_redshift_colors = not self.config.show_redshift_colors
            positions = self.nbody.get_positions()
            self.scene.update_swarm(positions)
            vis.update_geometry(self.scene.swarm)
            print(f"\n  {'✅' if self.config.show_redshift_colors else '❌'} Cores de redshift")
            return False
        
        # + — Aumentar warp
        def increase_warp(vis):
            self.config.warp_strength = min(self.config.warp_strength + 1.0, 30.0)
            self.scene.update_spacetime_grid()
            if self.scene.spacetime_grid:
                vis.update_geometry(self.scene.spacetime_grid)
            print(f"\n  🔺 Warp: {self.config.warp_strength:.1f}")
            return False
        
        # - — Diminuir warp
        def decrease_warp(vis):
            self.config.warp_strength = max(self.config.warp_strength - 1.0, 0.0)
            self.scene.update_spacetime_grid()
            if self.scene.spacetime_grid:
                vis.update_geometry(self.scene.spacetime_grid)
            print(f"\n  🔻 Warp: {self.config.warp_strength:.1f}")
            return False
        
        # Q/ESC — Sair
        def quit_sim(vis):
            self._running = False
            print("\n  ⏹️  Encerrando...")
            return False
        
        # Registra as callbacks
        # Códigos ASCII: M=77, G=71, L=76, H=72, T=84, R=82, +=61, -=45, Q=81, ESC=256
        self.vis.register_key_callback(77, toggle_metric)    # M
        self.vis.register_key_callback(71, toggle_grid)      # G
        self.vis.register_key_callback(76, toggle_lensing)   # L
        self.vis.register_key_callback(72, toggle_horizon)   # H
        self.vis.register_key_callback(84, toggle_geodesic)  # T
        self.vis.register_key_callback(82, toggle_redshift)  # R
        self.vis.register_key_callback(61, increase_warp)    # +
        self.vis.register_key_callback(45, decrease_warp)    # -
        self.vis.register_key_callback(81, quit_sim)         # Q
        self.vis.register_key_callback(256, quit_sim)        # ESC
