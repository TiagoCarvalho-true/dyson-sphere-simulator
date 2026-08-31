"""
Gerenciador de cena Open3D para a simulação da Esfera de Dyson.

Cria e gerencia todos os elementos visuais:
- Estrela central com glow
- Enxame de satélites (PointCloud)
- Anéis orbitais (LineSet)
- Grade de espaço-tempo distorcida (LineSet)
- Horizonte de eventos (TriangleMesh esfera escura)
- Ergosfera (TriangleMesh semi-transparente, só Kerr)
- Trajetória geodésica (LineSet)
- Estrelas de fundo para lensing (PointCloud)
"""

import numpy as np
import open3d as o3d
from typing import List, Optional, Tuple

from physics.constants import SimConfig
from physics.gr_engine import GREngine


class DysonScene:
    """Gerencia todos os objetos 3D da cena."""
    
    def __init__(self, config: SimConfig, gr_engine: GREngine):
        self.config = config
        self.gr = gr_engine
        
        # Geometrias Open3D
        self.star: Optional[o3d.geometry.TriangleMesh] = None
        self.glow: Optional[o3d.geometry.PointCloud] = None
        self.swarm: Optional[o3d.geometry.PointCloud] = None
        self.rings: List[o3d.geometry.LineSet] = []
        self.spacetime_grid: Optional[o3d.geometry.LineSet] = None
        self.event_horizon: Optional[o3d.geometry.TriangleMesh] = None
        self.ergosphere: Optional[o3d.geometry.TriangleMesh] = None
        self.geodesic_line: Optional[o3d.geometry.LineSet] = None
        self.background_stars: Optional[o3d.geometry.PointCloud] = None
        self.null_geodesic_lines: List[o3d.geometry.LineSet] = []
        
        # Estado original (para recalcular sem drift)
        self._grid_original_points: Optional[np.ndarray] = None
        self._swarm_original_points: Optional[np.ndarray] = None
        self._bg_star_original_points: Optional[np.ndarray] = None
    
    def build_all(self) -> List[o3d.geometry.Geometry3D]:
        """Constrói todos os elementos da cena.
        
        Returns:
            Lista de geometrias para adicionar ao Visualizer.
        """
        geometries = []
        
        # 1. Estrela central
        self._build_star()
        geometries.append(self.star)
        geometries.append(self.glow)
        
        # 2. Horizonte de eventos
        if self.config.show_event_horizon:
            self._build_event_horizon()
            geometries.append(self.event_horizon)
            if self.config.metric == "Kerr" and self.ergosphere is not None:
                geometries.append(self.ergosphere)
        
        # 3. Grade de espaço-tempo
        if self.config.show_spacetime_grid:
            self._build_spacetime_grid()
            geometries.append(self.spacetime_grid)
        
        # 4. Trajetória geodésica
        if self.config.show_geodesic:
            self._build_geodesic()
            if self.geodesic_line is not None:
                geometries.append(self.geodesic_line)
        
        # 5. Estrelas de fundo (para lensing)
        if self.config.show_lensing:
            self._build_background_stars()
            geometries.append(self.background_stars)
        
        # 6. Anéis orbitais
        self._build_rings()
        geometries.extend(self.rings)
        
        return geometries
    
    def build_swarm(self, positions: np.ndarray) -> o3d.geometry.PointCloud:
        """Constrói o enxame de satélites a partir de posições.
        
        Args:
            positions: Array (N, 3) com posições cartesianas.
            
        Returns:
            PointCloud do enxame.
        """
        self._swarm_original_points = positions.copy()
        
        self.swarm = o3d.geometry.PointCloud()
        self.swarm.points = o3d.utility.Vector3dVector(positions)
        
        # Colorir por dilatação temporal (redshift visual)
        if self.config.show_redshift_colors:
            self._update_swarm_colors(positions)
        else:
            # Gradiente azul-branco baseado em altura
            colors = self._height_gradient_colors(positions)
            self.swarm.colors = o3d.utility.Vector3dVector(colors)
        
        return self.swarm
    
    def update_swarm(self, positions: np.ndarray):
        """Atualiza posições e cores do enxame.
        
        Args:
            positions: Array (N, 3) com novas posições.
        """
        self.swarm.points = o3d.utility.Vector3dVector(positions)
        
        if self.config.show_redshift_colors:
            self._update_swarm_colors(positions)
    
    def update_spacetime_grid(self):
        """Recalcula a distorção da grade de espaço-tempo."""
        if self._grid_original_points is None or self.spacetime_grid is None:
            return
        
        warped = self.gr.spacetime_warp(
            self._grid_original_points,
            center=np.zeros(3),
            strength=self.config.warp_strength,
        )
        
        self.spacetime_grid.points = o3d.utility.Vector3dVector(warped)
    
    def update_lensing(self):
        """Atualiza as estrelas de fundo com efeito de lensing."""
        if self._bg_star_original_points is None or self.background_stars is None:
            return
        
        # Lensing simplificado: desloca estrelas radialmente em relação ao centro
        points = self._bg_star_original_points.copy()
        center = np.zeros(3)
        
        vectors = points - center
        distances = np.linalg.norm(vectors, axis=1)
        distances = np.maximum(distances, 1e-6)
        
        # Deflexão angular: Δθ = 4GM/(c²b) ≈ 2r_s/b
        # Em unidades geométricas: Δθ = 2r_s / distance
        deflection = 2.0 * self.gr.r_s / distances
        deflection = np.clip(deflection, 0.0, 0.3)
        
        # Move estrelas em direção perpendicular ao vetor radial (efeito de anel de Einstein)
        # Simplificação: move em direção tangencial no plano XZ
        tangential = np.zeros_like(vectors)
        tangential[:, 0] = -vectors[:, 2]
        tangential[:, 2] = vectors[:, 0]
        norms = np.linalg.norm(tangential, axis=1)
        norms = np.maximum(norms, 1e-6)
        tangential /= norms[:, np.newaxis]
        
        # Puxa estrelas em direção ao centro (magnificação)
        direction = vectors / distances[:, np.newaxis]
        lensed = points - direction * deflection[:, np.newaxis] * 3.0
        
        self.background_stars.points = o3d.utility.Vector3dVector(lensed)
    
    def rebuild_for_metric_change(self):
        """Reconstrói elementos que dependem da métrica (horizonte, ergosfera, geodésica, grid)."""
        # Horizonte de eventos
        if self.config.show_event_horizon and self.event_horizon is not None:
            r_h = self.gr.get_event_horizon_radius()
            new_horizon = o3d.geometry.TriangleMesh.create_sphere(radius=r_h, resolution=30)
            new_horizon.paint_uniform_color([0.05, 0.05, 0.05])
            new_horizon.compute_vertex_normals()
            # Copia vértices e triângulos para o mesh existente (in-place update)
            self.event_horizon.vertices = new_horizon.vertices
            self.event_horizon.triangles = new_horizon.triangles
            self.event_horizon.vertex_normals = new_horizon.vertex_normals
        
        # Ergosfera (só Kerr)
        if self.ergosphere is not None:
            if self.config.metric == "Kerr" and self.gr.spin > 0:
                r_ergo = self.gr.get_ergosphere_radius(theta=np.pi / 2)
                new_ergo = o3d.geometry.TriangleMesh.create_sphere(radius=r_ergo, resolution=20)
                new_ergo.paint_uniform_color([0.15, 0.0, 0.3])
                new_ergo.compute_vertex_normals()
                self.ergosphere.vertices = new_ergo.vertices
                self.ergosphere.triangles = new_ergo.triangles
                self.ergosphere.vertex_normals = new_ergo.vertex_normals
        
        # Geodésica
        if self.config.show_geodesic:
            self._rebuild_geodesic()
        
        # Grade de espaço-tempo
        if self.config.show_spacetime_grid:
            self.update_spacetime_grid()
    
    # ────────────────────────────────────────────────────────
    # CONSTRUTORES PRIVADOS
    # ────────────────────────────────────────────────────────
    
    def _build_star(self):
        """Cria a estrela central com efeito de glow."""
        r = self.config.star_radius
        
        # Mesh da estrela
        self.star = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=30)
        self.star.paint_uniform_color([1.0, 0.7, 0.0])  # Dourado
        self.star.compute_vertex_normals()
        
        # Nuvem de glow (pontos difusos em volta)
        np.random.seed(123)
        num_glow = 3000
        glow_pts = np.random.uniform(-r * 2.0, r * 2.0, (num_glow, 3))
        glow_dist = np.linalg.norm(glow_pts, axis=1)
        mask = (glow_dist > r * 1.1) & (glow_dist < r * 2.0)
        glow_pts = glow_pts[mask]
        
        self.glow = o3d.geometry.PointCloud()
        self.glow.points = o3d.utility.Vector3dVector(glow_pts)
        
        # Cor do glow: gradiente radial (amarelo brilhante → laranja tênue)
        glow_dists = np.linalg.norm(glow_pts, axis=1)
        t = (glow_dists - r) / (r * 1.0)
        t = np.clip(t, 0, 1)
        colors = np.zeros((len(glow_pts), 3))
        colors[:, 0] = 1.0                    # R: sempre alto
        colors[:, 1] = 0.9 - 0.4 * t          # G: diminui com distância
        colors[:, 2] = 0.5 - 0.3 * t          # B: diminui mais
        self.glow.colors = o3d.utility.Vector3dVector(colors)
    
    def _build_event_horizon(self):
        """Cria a esfera escura do horizonte de eventos."""
        r_h = self.gr.get_event_horizon_radius()
        
        self.event_horizon = o3d.geometry.TriangleMesh.create_sphere(radius=r_h, resolution=30)
        self.event_horizon.paint_uniform_color([0.05, 0.05, 0.05])  # Quase preto
        self.event_horizon.compute_vertex_normals()
        
        # Ergosfera (só para Kerr)
        if self.config.metric == "Kerr" and self.gr.spin > 0:
            r_ergo = self.gr.get_ergosphere_radius(theta=np.pi / 2)
            if r_ergo > r_h * 1.05:  # Só mostra se visivelmente diferente
                self.ergosphere = o3d.geometry.TriangleMesh.create_sphere(radius=r_ergo, resolution=20)
                self.ergosphere.paint_uniform_color([0.15, 0.0, 0.3])  # Roxo escuro
                self.ergosphere.compute_vertex_normals()
    
    def _build_spacetime_grid(self):
        """Cria a grade de espaço-tempo no plano equatorial (XZ)."""
        size = self.config.grid_size
        res = self.config.grid_resolution
        
        coords = np.linspace(-size, size, res)
        
        points = []
        lines = []
        point_idx = 0
        
        # Linhas paralelas ao eixo X (variando Z)
        for z in coords:
            row_start = point_idx
            for x in coords:
                points.append([x, 0.0, z])
                if point_idx > row_start:
                    lines.append([point_idx - 1, point_idx])
                point_idx += 1
        
        # Linhas paralelas ao eixo Z (variando X)
        for x in coords:
            col_start = point_idx
            for z in coords:
                points.append([x, 0.0, z])
                if point_idx > col_start:
                    lines.append([point_idx - 1, point_idx])
                point_idx += 1
        
        points = np.array(points)
        self._grid_original_points = points.copy()
        
        # Aplica distorção inicial
        warped = self.gr.spacetime_warp(
            points,
            center=np.zeros(3),
            strength=self.config.warp_strength,
        )
        
        self.spacetime_grid = o3d.geometry.LineSet()
        self.spacetime_grid.points = o3d.utility.Vector3dVector(warped)
        self.spacetime_grid.lines = o3d.utility.Vector2iVector(lines)
        
        # Colorir linhas: gradiente de cor baseado na distância ao centro
        line_colors = []
        for line in lines:
            p1, p2 = warped[line[0]], warped[line[1]]
            mid = (p1 + p2) / 2.0
            dist = np.linalg.norm(mid)
            # Perto: ciano brilhante → Longe: azul escuro
            t = min(dist / size, 1.0)
            line_colors.append([0.0 + 0.1 * t, 0.8 - 0.5 * t, 1.0 - 0.3 * t])
        
        self.spacetime_grid.colors = o3d.utility.Vector3dVector(line_colors)
    
    def _build_geodesic(self):
        """Calcula e visualiza a trajetória geodésica demo."""
        try:
            position = [
                self.config.geodesic_start_r,
                self.config.geodesic_start_theta,
                self.config.geodesic_start_phi,
            ]
            momentum = [
                self.config.geodesic_momentum_r,
                self.config.geodesic_momentum_theta,
                self.config.geodesic_momentum_phi,
            ]
            
            trajectory = self.gr.compute_geodesic(
                position=position,
                momentum=momentum,
                steps=self.config.geodesic_steps,
                delta=self.config.geodesic_delta,
            )
            
            if len(trajectory) < 2:
                self.geodesic_line = None
                return
            
            # Cria LineSet da trajetória
            lines = [[i, i + 1] for i in range(len(trajectory) - 1)]
            
            self.geodesic_line = o3d.geometry.LineSet()
            self.geodesic_line.points = o3d.utility.Vector3dVector(trajectory)
            self.geodesic_line.lines = o3d.utility.Vector2iVector(lines)
            
            # Cor: gradiente ao longo da trajetória (verde → amarelo → vermelho)
            line_colors = []
            for i in range(len(lines)):
                t = i / max(len(lines) - 1, 1)
                # Verde → Amarelo → Vermelho
                if t < 0.5:
                    r = t * 2.0
                    g = 1.0
                else:
                    r = 1.0
                    g = 1.0 - (t - 0.5) * 2.0
                line_colors.append([r, g, 0.0])
            
            self.geodesic_line.colors = o3d.utility.Vector3dVector(line_colors)
            
        except Exception as e:
            print(f"⚠️  Erro ao calcular geodésica: {e}")
            self.geodesic_line = None
    
    def _rebuild_geodesic(self):
        """Recalcula geodésica quando a métrica muda."""
        if self.geodesic_line is None:
            return
        
        try:
            position = [
                self.config.geodesic_start_r,
                self.config.geodesic_start_theta,
                self.config.geodesic_start_phi,
            ]
            momentum = [
                self.config.geodesic_momentum_r,
                self.config.geodesic_momentum_theta,
                self.config.geodesic_momentum_phi,
            ]
            
            trajectory = self.gr.compute_geodesic(
                position=position,
                momentum=momentum,
                steps=self.config.geodesic_steps,
                delta=self.config.geodesic_delta,
            )
            
            if len(trajectory) < 2:
                return
            
            lines = [[i, i + 1] for i in range(len(trajectory) - 1)]
            
            self.geodesic_line.points = o3d.utility.Vector3dVector(trajectory)
            self.geodesic_line.lines = o3d.utility.Vector2iVector(lines)
            
            line_colors = []
            for i in range(len(lines)):
                t = i / max(len(lines) - 1, 1)
                if t < 0.5:
                    r = t * 2.0
                    g = 1.0
                else:
                    r = 1.0
                    g = 1.0 - (t - 0.5) * 2.0
                line_colors.append([r, g, 0.0])
            
            self.geodesic_line.colors = o3d.utility.Vector3dVector(line_colors)
            
        except Exception as e:
            print(f"⚠️  Erro ao recalcular geodésica: {e}")
    
    def _build_background_stars(self):
        """Cria campo de estrelas de fundo para efeito de lensing."""
        np.random.seed(999)
        num_stars = 2000
        
        # Estrelas em esfera distante
        distance = self.config.grid_size * 2.5
        
        phi = np.arccos(1 - 2 * np.random.rand(num_stars))
        theta = 2 * np.pi * np.random.rand(num_stars)
        
        x = distance * np.sin(phi) * np.cos(theta)
        y = distance * np.sin(phi) * np.sin(theta)
        z = distance * np.cos(phi)
        
        points = np.column_stack((x, y, z))
        self._bg_star_original_points = points.copy()
        
        self.background_stars = o3d.geometry.PointCloud()
        self.background_stars.points = o3d.utility.Vector3dVector(points)
        
        # Cores variadas de estrelas (branco, azul claro, amarelo claro)
        colors = np.ones((num_stars, 3))
        for i in range(num_stars):
            star_type = np.random.random()
            if star_type < 0.3:
                colors[i] = [0.8, 0.9, 1.0]    # Azul-branco
            elif star_type < 0.5:
                colors[i] = [1.0, 1.0, 0.8]    # Amarelo claro
            else:
                brightness = 0.5 + 0.5 * np.random.random()
                colors[i] = [brightness, brightness, brightness]
        
        self.background_stars.colors = o3d.utility.Vector3dVector(colors)
    
    def _build_rings(self):
        """Cria anéis orbitais estilo megaestrutura."""
        r = self.config.shell_radius
        
        ring_configs = [
            (r + 0.5, [0.0, 0.8, 1.0], 0, 'x'),       # Equatorial (ciano)
            (r + 0.8, [0.8, 0.2, 0.8], 45, 'x'),       # Inclinado 45° (roxo)
            (r + 0.2, [0.2, 0.8, 0.2], 60, 'y'),       # Inclinado 60° (verde)
        ]
        
        self.rings = []
        for radius, color, tilt_angle, tilt_axis in ring_configs:
            ring = self._create_ring(radius, color, 150, tilt_angle, tilt_axis)
            self.rings.append(ring)
    
    def _create_ring(
        self,
        radius: float,
        color: List[float],
        num_segments: int = 150,
        tilt_angle: float = 0,
        tilt_axis: str = 'x',
    ) -> o3d.geometry.LineSet:
        """Cria um anel orbital como LineSet."""
        angles = np.linspace(0, 2 * np.pi, num_segments)
        points = np.zeros((num_segments, 3))
        points[:, 0] = radius * np.cos(angles)
        points[:, 2] = radius * np.sin(angles)
        
        if tilt_angle != 0:
            theta = np.radians(tilt_angle)
            if tilt_axis == 'x':
                rot = np.array([
                    [1, 0, 0],
                    [0, np.cos(theta), -np.sin(theta)],
                    [0, np.sin(theta), np.cos(theta)],
                ])
            else:
                rot = np.array([
                    [np.cos(theta), 0, np.sin(theta)],
                    [0, 1, 0],
                    [-np.sin(theta), 0, np.cos(theta)],
                ])
            points = points @ rot.T
        
        lines = [[i, (i + 1) % num_segments] for i in range(num_segments)]
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.paint_uniform_color(color)
        
        return line_set
    
    def _update_swarm_colors(self, positions: np.ndarray):
        """Atualiza cores do enxame baseado em dilatação temporal / redshift.
        
        Perto da massa: vermelho (redshift alto)
        Longe: azul-branco (redshift baixo)
        """
        distances = np.linalg.norm(positions, axis=1)
        dilation = self.gr.get_time_dilation_at_points(distances)
        
        # Mapeia dilation [0, 1] para cores
        # dilation = 0 → vermelho escuro (perto do horizonte)
        # dilation = 1 → azul-branco (longe)
        colors = np.zeros((len(dilation), 3))
        
        for i, d in enumerate(dilation):
            if d < 0.3:
                # Vermelho escuro (zona perigosa)
                colors[i] = [0.8 + 0.2 * d, 0.1 * d, 0.0]
            elif d < 0.7:
                # Laranja → amarelo (transição)
                t = (d - 0.3) / 0.4
                colors[i] = [1.0 - 0.3 * t, 0.3 + 0.5 * t, 0.1 * t]
            else:
                # Azul-branco (zona segura)
                t = (d - 0.7) / 0.3
                colors[i] = [0.7 - 0.5 * t, 0.8, 0.8 + 0.2 * t]
        
        self.swarm.colors = o3d.utility.Vector3dVector(colors)
    
    def _height_gradient_colors(self, positions: np.ndarray) -> np.ndarray:
        """Gradiente de cor baseado na altura Y (azul → branco)."""
        y = positions[:, 1]
        r = self.config.shell_radius
        y_norm = (y / r) / 2.0 + 0.5
        y_norm = np.clip(y_norm, 0, 1)
        
        colors = np.zeros((len(y), 3))
        colors[:, 0] = y_norm * 0.8 + 0.2
        colors[:, 1] = y_norm * 0.8 + 0.2
        colors[:, 2] = 1.0
        
        return colors
    
    def get_all_geometries(self) -> List[o3d.geometry.Geometry3D]:
        """Retorna lista de todas as geometrias ativas para atualização."""
        geoms = []
        
        if self.star: geoms.append(self.star)
        if self.glow: geoms.append(self.glow)
        if self.swarm: geoms.append(self.swarm)
        if self.event_horizon: geoms.append(self.event_horizon)
        if self.ergosphere: geoms.append(self.ergosphere)
        if self.spacetime_grid: geoms.append(self.spacetime_grid)
        if self.geodesic_line: geoms.append(self.geodesic_line)
        if self.background_stars: geoms.append(self.background_stars)
        geoms.extend(self.rings)
        
        return geoms
