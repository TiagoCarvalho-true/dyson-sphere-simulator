"""
Constantes físicas, conversão de unidades e propriedades de materiais teóricos
para a simulação da Esfera de Dyson com Relatividade Geral.

Todas as constantes em SI. Funções de conversão para unidades geométricas (G=c=1).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict


# ════════════════════════════════════════════════════════════
# CONSTANTES FUNDAMENTAIS (SI)
# ════════════════════════════════════════════════════════════
LIGHT_SPEED = 2.998e8          # m/s
GRAV_CONST = 6.674e-11         # m³/(kg·s²)
SOLAR_MASS_KG = 1.989e30       # kg
STEFAN_BOLTZMANN = 5.670e-8    # W/(m²·K⁴)
PROTON_MASS = 1.673e-27        # kg
THOMSON_CROSS = 6.652e-29      # m²
SOLAR_LUMINOSITY = 3.828e26    # W
AU_METERS = 1.496e11           # m


# ════════════════════════════════════════════════════════════
# FUNÇÕES DE CONVERSÃO DE UNIDADES
# ════════════════════════════════════════════════════════════

def solar_mass_to_kg(mass_solar: float) -> float:
    """Converte massa solar para kg."""
    return mass_solar * SOLAR_MASS_KG


def kg_to_geometric(mass_kg: float) -> float:
    """Converte massa em kg para unidades geométricas (G=c=1).
    
    Em unidades geométricas, M_geo = G * M / c²  (tem dimensão de comprimento).
    """
    return GRAV_CONST * mass_kg / (LIGHT_SPEED ** 2)


def schwarzschild_radius(mass_kg: float) -> float:
    """Calcula o raio de Schwarzschild em metros.
    
    r_s = 2GM/c²
    
    Para o Sol: r_s ≈ 2953 m (~3 km)
    """
    return 2.0 * GRAV_CONST * mass_kg / (LIGHT_SPEED ** 2)


def schwarzschild_radius_geometric(mass_geo: float) -> float:
    """Raio de Schwarzschild em unidades geométricas.
    
    r_s = 2M (quando G=c=1)
    """
    return 2.0 * mass_geo


def eddington_luminosity(mass_kg: float) -> float:
    """Luminosidade de Eddington em Watts.
    
    L_edd = 4π G M m_p c / σ_T
    
    É o limite onde a pressão de radiação equilibra a gravidade.
    """
    return (4.0 * np.pi * GRAV_CONST * mass_kg * PROTON_MASS * LIGHT_SPEED) / THOMSON_CROSS


def time_dilation_factor(r: float, r_s: float) -> float:
    """Fator de dilatação temporal de Schwarzschild.
    
    τ/t = √(1 - r_s/r)
    
    Retorna 0 se r <= r_s (dentro do horizonte).
    """
    if r <= r_s:
        return 0.0
    return np.sqrt(1.0 - r_s / r)


def gravitational_redshift(r: float, r_s: float) -> float:
    """Fator de redshift gravitacional.
    
    z = 1/√(1 - r_s/r) - 1
    
    Retorna np.inf se r <= r_s.
    """
    if r <= r_s:
        return np.inf
    return 1.0 / np.sqrt(1.0 - r_s / r) - 1.0


# ════════════════════════════════════════════════════════════
# PROPRIEDADES DE MATERIAIS TEÓRICOS
# ════════════════════════════════════════════════════════════

@dataclass
class Material:
    """Propriedades de um material para a casca da Esfera de Dyson."""
    name: str
    density: float           # kg/m³
    yield_strength: float    # Pa (tensão de ruptura)
    young_modulus: float      # Pa (módulo de Young)
    thermal_limit: float     # K (temperatura máxima)
    description: str = ""


# Catálogo de materiais teóricos
MATERIALS: Dict[str, Material] = {
    "steel": Material(
        name="Aço Estrutural (ASTM A36)",
        density=7850.0,
        yield_strength=250e6,       # 250 MPa
        young_modulus=200e9,         # 200 GPa
        thermal_limit=700.0,
        description="Material convencional de referência"
    ),
    "titanium": Material(
        name="Liga de Titânio (Ti-6Al-4V)",
        density=4430.0,
        yield_strength=880e6,       # 880 MPa
        young_modulus=114e9,         # 114 GPa
        thermal_limit=600.0,
        description="Alta resistência, baixa densidade"
    ),
    "carbon_nanotube": Material(
        name="Nanotubos de Carbono (CNT)",
        density=1350.0,
        yield_strength=63e9,        # 63 GPa teórico
        young_modulus=1e12,          # 1 TPa
        thermal_limit=3000.0,
        description="Material teórico com propriedades extremas"
    ),
    "graphene": Material(
        name="Grafeno Monocamada",
        density=2267.0,
        yield_strength=130e9,       # 130 GPa teórico
        young_modulus=1e12,          # 1 TPa
        thermal_limit=3000.0,
        description="O material mais resistente conhecido (teórico)"
    ),
    "diamond": Material(
        name="Diamante Sintético",
        density=3510.0,
        yield_strength=2.8e9,       # 2.8 GPa
        young_modulus=1.22e12,       # 1.22 TPa
        thermal_limit=1800.0,
        description="Alta dureza, mas frágil sob tensão"
    ),
}


# ════════════════════════════════════════════════════════════
# CONFIGURAÇÃO DA SIMULAÇÃO
# ════════════════════════════════════════════════════════════

@dataclass
class SimConfig:
    """Configuração completa da simulação Esfera de Dyson + GR."""
    
    # ── Estrela Central ──
    mass: float = 2.0                   # Massa em unidades geométricas (G=c=1)
    metric: str = "Schwarzschild"       # "Schwarzschild" ou "Kerr"
    spin: float = 0.0                   # Parâmetro de spin de Kerr (a), 0 <= a < 1
    star_radius: float = 1.0            # Raio visual da estrela
    
    # ── Enxame de Satélites ──
    num_satellites: int = 3000          # Quantidade de satélites no enxame
    shell_radius: float = 10.0          # Raio da esfera de Dyson (em r_s)
    shell_jitter: float = 0.3           # Variação aleatória no raio
    
    # ── Dinâmica N-body (REBOUND) ──
    use_nbody: bool = True              # Usar REBOUND para dinâmica orbital
    nbody_dt: float = 0.01             # Timestep do integrador
    nbody_satellites: int = 500         # Satélites simulados pelo REBOUND
    
    # ── Geodésica Demo ──
    geodesic_start_r: float = 40.0
    geodesic_start_theta: float = 1.5708  # π/2
    geodesic_start_phi: float = 0.0
    geodesic_momentum_r: float = 0.0
    geodesic_momentum_theta: float = 0.0
    geodesic_momentum_phi: float = 3.83
    geodesic_steps: int = 800
    geodesic_delta: float = 0.5
    
    # ── Grade de Espaço-tempo ──
    show_spacetime_grid: bool = True
    grid_size: float = 30.0             # Extensão da grade
    grid_resolution: int = 25           # Linhas por eixo
    warp_strength: float = 8.0          # Intensidade visual da distorção
    
    # ── Efeitos Visuais ──
    show_geodesic: bool = True
    show_event_horizon: bool = True
    show_lensing: bool = True
    show_redshift_colors: bool = True
    
    # ── Animação ──
    rotation_speed: float = 0.003
    animation_dt: float = 0.02          # Timestep da animação (s)
    
    # ── Janela ──
    window_width: int = 1280
    window_height: int = 960
    window_title: str = "🌌 Esfera de Dyson — Simulação com Relatividade Geral"
    
    # ── Material da Casca ──
    material: str = "graphene"          # Chave do catálogo MATERIALS
