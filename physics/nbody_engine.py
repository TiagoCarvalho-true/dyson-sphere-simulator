"""
Motor N-Body usando REBOUND para dinâmica orbital do enxame de satélites.

Simula milhares de satélites como partículas-teste (m=0) orbitando
a estrela/BH central, com dinâmica orbital Kepleriana real.

Usa o integrador WHFast (simplético) para performance em tempo real.
"""

import numpy as np
from typing import Optional


class NBodyEngine:
    """Motor N-body para o enxame da Esfera de Dyson.
    
    Cada satélite é uma partícula-teste (m=0) em órbita ao redor 
    da massa central. Isso permite O(N) scaling com milhares de partículas.
    
    O integrador WHFast é simplético — conserva energia a longo prazo,
    essencial para órbitas estáveis.
    """
    
    def __init__(
        self,
        central_mass: float = 1.0,
        num_satellites: int = 500,
        shell_radius: float = 10.0,
        shell_jitter: float = 0.3,
        dt: float = 0.01,
    ):
        """
        Args:
            central_mass: Massa da estrela central (em unidades onde G=1).
            num_satellites: Número de satélites-teste.
            shell_radius: Raio médio da casca (semi-eixo maior).
            shell_jitter: Variação no semi-eixo maior.
            dt: Timestep do integrador.
        """
        self._rebound_available = False
        self.num_satellites = num_satellites
        self.shell_radius = shell_radius
        self.central_mass = central_mass
        
        try:
            import rebound
            self._rebound_available = True
        except ImportError:
            print("⚠️  REBOUND não encontrado. Usando fallback de rotação simples.")
            self._init_fallback(num_satellites, shell_radius, shell_jitter)
            return
        
        self.sim = rebound.Simulation()
        self.sim.units = ('yr', 'AU', 'Msun')  # Unidades amigáveis
        
        # Estrela central
        self.sim.add(m=central_mass)
        
        # Gera enxame de satélites como partículas-teste
        np.random.seed(42)  # Reprodutibilidade
        for i in range(num_satellites):
            # Distribui anomalias verdadeiras uniformemente
            f = np.random.uniform(0, 2 * np.pi)
            
            # Semi-eixo maior com jitter
            a = shell_radius + np.random.uniform(-shell_jitter, shell_jitter)
            
            # Excentricidade baixa (órbitas quase circulares)
            e = np.random.uniform(0.0, 0.05)
            
            # Inclinação: distribuição gaussiana estreita (enxame no plano)
            # com alguns satélites em órbitas polares para visual
            if np.random.random() < 0.85:
                inc = np.random.normal(0.0, 0.1)  # Maioria no plano
            else:
                inc = np.random.uniform(0.3, np.pi / 3)  # Alguns inclinados
            
            # Argumento do periapse e longitude do nodo
            omega = np.random.uniform(0, 2 * np.pi)
            Omega = np.random.uniform(0, 2 * np.pi)
            
            self.sim.add(
                m=0.0,  # Partícula-teste
                a=a,
                e=e,
                inc=inc,
                omega=omega,
                Omega=Omega,
                f=f,
            )
        
        # Configura integrador
        self.sim.integrator = "whfast"
        self.sim.dt = dt
        
        # Move para frame do centro de massa
        self.sim.move_to_com()
        
        # Armazena posições iniciais para reset
        self._initial_positions = self.get_positions()
    
    def _init_fallback(self, num_satellites: int, shell_radius: float, shell_jitter: float):
        """Fallback sem REBOUND: distribuição estática com rotação simples."""
        np.random.seed(42)
        
        phi = np.arccos(1 - 2 * np.random.rand(num_satellites))
        theta = 2 * np.pi * np.random.rand(num_satellites)
        jitter = np.random.uniform(-shell_jitter, shell_jitter, num_satellites)
        r = shell_radius + jitter
        
        x = r * np.sin(phi) * np.cos(theta)
        y = r * np.sin(phi) * np.sin(theta)
        z = r * np.cos(phi)
        
        self._fallback_positions = np.column_stack((x, y, z))
        self._fallback_original = self._fallback_positions.copy()
        self._fallback_angle = 0.0
        self._initial_positions = self._fallback_positions.copy()
    
    def step(self, dt: float = 0.1):
        """Avança a simulação em dt.
        
        Args:
            dt: Intervalo de tempo para integrar.
        """
        if self._rebound_available:
            self.sim.integrate(self.sim.t + dt)
        else:
            # Fallback: rotação simples no eixo Y
            self._fallback_angle += dt * 0.5
            cos_a = np.cos(self._fallback_angle)
            sin_a = np.sin(self._fallback_angle)
            
            orig = self._fallback_original
            x_new = orig[:, 0] * cos_a - orig[:, 2] * sin_a
            z_new = orig[:, 0] * sin_a + orig[:, 2] * cos_a
            
            self._fallback_positions[:, 0] = x_new
            self._fallback_positions[:, 2] = z_new
    
    def get_positions(self) -> np.ndarray:
        """Retorna posições cartesianas de todos os satélites.
        
        Returns:
            Array (N, 3) com [x, y, z] de cada satélite.
        """
        if self._rebound_available:
            positions = []
            # Exclui partícula 0 (estrela central)
            for i in range(1, self.sim.N):
                p = self.sim.particles[i]
                positions.append([p.x, p.y, p.z])
            return np.array(positions)
        else:
            return self._fallback_positions.copy()
    
    def get_velocities(self) -> np.ndarray:
        """Retorna velocidades cartesianas de todos os satélites.
        
        Returns:
            Array (N, 3) com [vx, vy, vz] de cada satélite.
        """
        if self._rebound_available:
            velocities = []
            for i in range(1, self.sim.N):
                p = self.sim.particles[i]
                velocities.append([p.vx, p.vy, p.vz])
            return np.array(velocities)
        else:
            return np.zeros((self.num_satellites, 3))
    
    def get_orbital_elements(self) -> list:
        """Retorna elementos orbitais de todos os satélites.
        
        Returns:
            Lista de dicts com {a, e, inc, omega, Omega, f} para cada satélite.
        """
        if not self._rebound_available:
            return []
        
        elements = []
        for i in range(1, self.sim.N):
            orb = self.sim.particles[i].orbit(primary=self.sim.particles[0])
            elements.append({
                'a': orb.a,
                'e': orb.e,
                'inc': orb.inc,
                'omega': orb.omega,
                'Omega': orb.Omega,
                'f': orb.f,
            })
        return elements
    
    def get_current_time(self) -> float:
        """Retorna o tempo atual da simulação."""
        if self._rebound_available:
            return self.sim.t
        else:
            return self._fallback_angle / 0.5
    
    def reset(self):
        """Reseta a simulação para o estado inicial."""
        if self._rebound_available:
            # Recria a simulação
            self.__init__(
                central_mass=self.central_mass,
                num_satellites=self.num_satellites,
                shell_radius=self.shell_radius,
            )
        else:
            self._fallback_positions = self._fallback_original.copy()
            self._fallback_angle = 0.0
