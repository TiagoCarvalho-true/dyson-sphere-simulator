"""
Motor de Relatividade Geral para a simulação da Esfera de Dyson.

Encapsula cálculos de geodésicas (EinsteinPy), dilatação temporal,
redshift gravitacional e distorção da grade de espaço-tempo.

Suporta métricas Schwarzschild (sem rotação) e Kerr (com rotação).
Toggle entre métricas em runtime via set_metric().
"""

import numpy as np
from typing import Optional, Tuple, List

from physics.constants import (
    time_dilation_factor,
    gravitational_redshift,
    schwarzschild_radius_geometric,
)


class GREngine:
    """Motor de Relatividade Geral com suporte a Schwarzschild e Kerr.
    
    Calcula:
    - Geodésicas (trajetórias de partículas em espaço curvo)
    - Fator de dilatação temporal
    - Redshift gravitacional
    - Distorção da grade de espaço-tempo
    - Null geodésicas (trajetórias de fótons para lensing)
    
    Usa EinsteinPy internamente quando disponível, com fallback para
    cálculos analíticos simplificados.
    """
    
    def __init__(self, mass: float = 2.0, metric_type: str = "Schwarzschild", spin: float = 0.0):
        """
        Args:
            mass: Massa em unidades geométricas (G=c=1).
            metric_type: "Schwarzschild" ou "Kerr".
            spin: Parâmetro de spin de Kerr (a), 0 <= a < 1. Ignorado para Schwarzschild.
        """
        self.mass = mass
        self.metric_type = metric_type
        self.spin = np.clip(spin, 0.0, 0.999)
        self.r_s = schwarzschild_radius_geometric(mass)
        
        # Cache de geodésicas pré-calculadas
        self._geodesic_cache: Optional[np.ndarray] = None
        self._null_geodesic_cache: Optional[np.ndarray] = None
        
        # Tenta importar EinsteinPy
        self._einsteinpy_available = False
        try:
            from einsteinpy.geodesic import Timelike
            self._einsteinpy_available = True
        except ImportError:
            print("⚠️  EinsteinPy não encontrado. Usando fallback analítico para geodésicas.")
    
    def set_metric(self, metric_type: str, spin: float = 0.0):
        """Alterna entre métricas em runtime (para o toggle UI).
        
        Args:
            metric_type: "Schwarzschild" ou "Kerr"
            spin: Parâmetro de spin (só para Kerr)
        """
        self.metric_type = metric_type
        self.spin = np.clip(spin, 0.0, 0.999)
        # Invalida caches ao trocar métrica
        self._geodesic_cache = None
        self._null_geodesic_cache = None
    
    def compute_geodesic(
        self,
        position: List[float],
        momentum: List[float],
        steps: int = 800,
        delta: float = 0.5,
    ) -> np.ndarray:
        """Calcula a geodésica de uma partícula massiva (timelike).
        
        Args:
            position: [r, theta, phi] em coordenadas esféricas
            momentum: [p_r, p_theta, p_phi] momento conjugado
            steps: Número de passos da integração
            delta: Tamanho do passo
            
        Returns:
            Array (N, 3) com posições cartesianas [x, y, z]
        """
        if self._einsteinpy_available:
            return self._compute_geodesic_einsteinpy(position, momentum, steps, delta)
        else:
            return self._compute_geodesic_fallback(position, momentum, steps, delta)
    
    def _compute_geodesic_einsteinpy(
        self,
        position: List[float],
        momentum: List[float],
        steps: int,
        delta: float,
    ) -> np.ndarray:
        """Geodésica via EinsteinPy (preciso)."""
        try:
            from einsteinpy.geodesic import Timelike
            
            metric_name = self.metric_type
            metric_params = (self.spin,) if metric_name == "Kerr" else ()
            
            geod = Timelike(
                metric=metric_name,
                metric_params=metric_params,
                position=position,
                momentum=momentum,
                steps=steps,
                delta=delta,
                return_cartesian=True,
            )
            
            traj_raw = geod.trajectory
            
            # EinsteinPy trajectory pode retornar tuple ou ndarray dependendo da versao
            if isinstance(traj_raw, tuple):
                trajectory = np.array(traj_raw)
                # Se shape (N, M) com M>=4: [t, x, y, z, ...]
                if trajectory.ndim == 1:
                    trajectory = trajectory.reshape(-1, 1)
                # Pode vir como (4, N) ou (N, 4) — normaliza para (N, 4)
                if trajectory.shape[0] <= 10 and trajectory.shape[1] > 10:
                    trajectory = trajectory.T
            else:
                trajectory = np.asarray(traj_raw)
            
            # trajectory com colunas [t, x, y, z] ou [t, r, theta, phi]
            if trajectory.ndim == 2 and trajectory.shape[1] >= 4:
                cartesian = trajectory[:, 1:4]  # x, y, z
            elif trajectory.ndim == 2:
                cartesian = trajectory[:, :3]
            else:
                raise ValueError(f"Trajectory shape inesperado: {trajectory.shape}")
            
            self._geodesic_cache = cartesian
            return cartesian
            
        except Exception as e:
            print(f"[WARN] EinsteinPy geodesica falhou: {e}. Usando fallback.")
            return self._compute_geodesic_fallback(position, momentum, steps, delta)
    
    def _compute_geodesic_fallback(
        self,
        position: List[float],
        momentum: List[float],
        steps: int,
        delta: float,
    ) -> np.ndarray:
        """Geodésica via integração numérica simplificada (Runge-Kutta).
        
        Resolve as equações de geodésica de Schwarzschild numericamente.
        Para Kerr, usa aproximação com frame-dragging simplificado.
        """
        r0, theta0, phi0 = position
        pr0, ptheta0, pphi0 = momentum
        
        M = self.mass
        
        # Estado: [r, theta, phi, p_r, p_theta, p_phi]
        state = np.array([r0, theta0, phi0, pr0, ptheta0, pphi0], dtype=np.float64)
        
        trajectory_spherical = [state[:3].copy()]
        
        for _ in range(steps):
            state = self._rk4_step(state, delta, M)
            
            # Evita que r vá abaixo do horizonte
            if state[0] < self.r_s * 1.05:
                break
                
            trajectory_spherical.append(state[:3].copy())
        
        trajectory_spherical = np.array(trajectory_spherical)
        
        # Converte esféricas -> cartesianas
        cartesian = self._spherical_to_cartesian(trajectory_spherical)
        
        self._geodesic_cache = cartesian
        return cartesian
    
    def _geodesic_derivatives(self, state: np.ndarray, M: float) -> np.ndarray:
        """Derivadas das equações de geodésica de Schwarzschild.
        
        Equações de movimento em coordenadas de Schwarzschild (plano equatorial).
        """
        r, theta, phi, pr, ptheta, pphi = state
        
        r_s = 2.0 * M
        
        # Evita singularidade
        if r <= r_s * 1.01:
            return np.zeros(6)
        
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        
        # Evita divisão por zero em sin(theta)
        if abs(sin_theta) < 1e-10:
            sin_theta = 1e-10
        
        f = 1.0 - r_s / r  # Fator métrico de Schwarzschild
        
        # dr/dτ = f * p_r
        dr = f * pr
        
        # dθ/dτ = p_θ / r²
        dtheta = ptheta / (r ** 2)
        
        # dφ/dτ = p_φ / (r² sin²θ)
        dphi = pphi / (r ** 2 * sin_theta ** 2)
        
        # dp_r/dτ (força efetiva radial)
        dpr = -(M / (r ** 2)) + (ptheta ** 2) / (r ** 3) + (pphi ** 2) / (r ** 3 * sin_theta ** 2)
        
        # Correção de Kerr (frame-dragging simplificado)
        if self.metric_type == "Kerr" and self.spin > 0:
            a = self.spin * M
            # Termo de frame-dragging (aproximação de ordem mais baixa)
            omega_fd = 2.0 * a * M / (r ** 3)
            dphi += omega_fd
            dpr += -3.0 * a * M * pphi / (r ** 4)
        
        # dp_θ/dτ
        dptheta = (pphi ** 2 * cos_theta) / (r ** 2 * sin_theta ** 3)
        
        # dp_φ/dτ = 0 (momento angular conservado em Schwarzschild)
        dpphi = 0.0
        
        return np.array([dr, dtheta, dphi, dpr, dptheta, dpphi])
    
    def _rk4_step(self, state: np.ndarray, dt: float, M: float) -> np.ndarray:
        """Passo Runge-Kutta 4ª ordem."""
        k1 = self._geodesic_derivatives(state, M)
        k2 = self._geodesic_derivatives(state + 0.5 * dt * k1, M)
        k3 = self._geodesic_derivatives(state + 0.5 * dt * k2, M)
        k4 = self._geodesic_derivatives(state + dt * k3, M)
        
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    
    def _spherical_to_cartesian(self, spherical: np.ndarray) -> np.ndarray:
        """Converte array (N,3) de [r, θ, φ] para [x, y, z]."""
        r = spherical[:, 0]
        theta = spherical[:, 1]
        phi = spherical[:, 2]
        
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        
        return np.column_stack((x, y, z))
    
    def compute_null_geodesics(
        self,
        num_rays: int = 24,
        source_distance: float = 50.0,
        steps: int = 500,
        delta: float = 0.3,
    ) -> List[np.ndarray]:
        """Calcula geodésicas nulas (fótons) para efeito de lensing gravitacional.
        
        Gera raios de luz vindos de uma distância fixa em diferentes ângulos,
        mostrando como a massa central curva seus caminhos.
        
        Returns:
            Lista de arrays (N, 3) cartesianos, um por raio.
        """
        rays = []
        
        for i in range(num_rays):
            angle = 2.0 * np.pi * i / num_rays
            
            # Posição inicial: longe, no plano equatorial
            r0 = source_distance
            theta0 = np.pi / 2
            phi0 = angle
            
            # Momento: dirigido para o centro com leve desvio angular
            impact_param = self.r_s * 3.0 + (i % 5) * self.r_s * 0.5
            pr0 = -1.0
            ptheta0 = 0.0
            pphi0 = impact_param / r0
            
            try:
                ray = self._compute_geodesic_fallback(
                    [r0, theta0, phi0],
                    [pr0, ptheta0, pphi0],
                    steps=steps,
                    delta=delta,
                )
                rays.append(ray)
            except Exception:
                continue
        
        return rays
    
    def get_time_dilation_at_points(self, distances: np.ndarray) -> np.ndarray:
        """Calcula fator de dilatação temporal para um array de distâncias.
        
        Args:
            distances: Array (N,) com distâncias radiais ao centro.
            
        Returns:
            Array (N,) com fatores de dilatação (0 a 1).
        """
        result = np.ones_like(distances)
        valid = distances > self.r_s
        result[valid] = np.sqrt(1.0 - self.r_s / distances[valid])
        result[~valid] = 0.0
        return result
    
    def get_redshift_at_points(self, distances: np.ndarray) -> np.ndarray:
        """Calcula redshift gravitacional para um array de distâncias.
        
        Args:
            distances: Array (N,) com distâncias radiais.
            
        Returns:
            Array (N,) com z (redshift). Clipped a [0, 10] para visualização.
        """
        result = np.zeros_like(distances)
        valid = distances > self.r_s
        result[valid] = 1.0 / np.sqrt(1.0 - self.r_s / distances[valid]) - 1.0
        result[~valid] = 10.0  # Cap para visualização
        return np.clip(result, 0.0, 10.0)
    
    def spacetime_warp(
        self,
        grid_points: np.ndarray,
        center: np.ndarray = None,
        strength: float = 1.0,
    ) -> np.ndarray:
        """Distorce uma grade de pontos 3D baseado na curvatura do espaço-tempo.
        
        Inspirado no spacetimeWarp() do black-hole-analyzer, adaptado para 3D.
        
        A distorção puxa pontos em direção ao centro com intensidade proporcional
        a 1/r², simulando visualmente o efeito de um poço gravitacional.
        
        Args:
            grid_points: Array (N, 3) com coordenadas da grade.
            center: Array (3,) com posição do centro de massa. Default: origem.
            strength: Multiplicador da intensidade visual da distorção.
            
        Returns:
            Array (N, 3) com coordenadas distorcidas.
        """
        if center is None:
            center = np.zeros(3)
        
        # Vetores do centro a cada ponto
        vectors = grid_points - center
        distances = np.linalg.norm(vectors, axis=1)
        
        # Evita divisão por zero
        distances = np.maximum(distances, 1e-6)
        
        # Fator de warp baseado na métrica de Schwarzschild
        # Quanto mais perto, maior o deslocamento em direção ao centro
        # warp = strength * r_s / r * (r_s / r) = strength * (r_s/r)²
        warp_factor = strength * (self.r_s / distances) ** 2
        
        # Limita warp para não colapsar pontos no centro
        warp_factor = np.clip(warp_factor, 0.0, 0.8)
        
        # Puxa pontos em direção ao centro
        # Para Kerr, adiciona um componente de torção (frame-dragging visual)
        direction = vectors / distances[:, np.newaxis]
        displacement = direction * warp_factor[:, np.newaxis] * distances[:, np.newaxis]
        
        warped = grid_points - displacement
        
        # Frame-dragging visual para Kerr: adiciona torção tangencial
        if self.metric_type == "Kerr" and self.spin > 0:
            # Componente tangencial perpendicular ao vetor radial (no plano XY)
            tangential = np.zeros_like(vectors)
            tangential[:, 0] = -direction[:, 1]  # Perpendicular: (-y, x, 0)
            tangential[:, 1] = direction[:, 0]
            
            # Intensidade do frame-dragging diminui com r³
            fd_strength = self.spin * self.r_s * strength * 0.5 / (distances ** 2)
            fd_strength = np.clip(fd_strength, 0.0, 0.5)
            
            warped += tangential * fd_strength[:, np.newaxis] * distances[:, np.newaxis]
        
        return warped
    
    def get_event_horizon_radius(self) -> float:
        """Retorna o raio do horizonte de eventos.
        
        Schwarzschild: r_+ = 2M = r_s
        Kerr: r_+ = M + √(M² - a²)
        """
        if self.metric_type == "Kerr" and self.spin > 0:
            return self.mass + np.sqrt(self.mass ** 2 - (self.spin * self.mass) ** 2)
        return self.r_s
    
    def get_ergosphere_radius(self, theta: float = np.pi / 2) -> float:
        """Retorna o raio da ergosfera (só Kerr).
        
        r_ergo = M + √(M² - a²cos²θ)
        
        No equador (θ=π/2): r_ergo = 2M = r_s (coincide com Schwarzschild)
        Nos polos (θ=0,π): r_ergo = r_+ (coincide com horizonte)
        """
        if self.metric_type != "Kerr" or self.spin <= 0:
            return self.r_s
        
        a = self.spin * self.mass
        return self.mass + np.sqrt(self.mass ** 2 - a ** 2 * np.cos(theta) ** 2)
    
    def get_isco_radius(self) -> float:
        """Retorna o raio da ISCO (Innermost Stable Circular Orbit).
        
        Schwarzschild: r_ISCO = 6M = 3 r_s
        Kerr (prograde): r_ISCO depende do spin (menor para spin alto)
        """
        if self.metric_type == "Kerr" and self.spin > 0:
            # Fórmula de Bardeen, Press, Teukolsky (1972) para órbita prograde
            a = self.spin
            Z1 = 1 + (1 - a ** 2) ** (1.0 / 3.0) * ((1 + a) ** (1.0 / 3.0) + (1 - a) ** (1.0 / 3.0))
            Z2 = np.sqrt(3 * a ** 2 + Z1 ** 2)
            return self.mass * (3 + Z2 - np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2)))
        
        return 3.0 * self.r_s  # 6M
