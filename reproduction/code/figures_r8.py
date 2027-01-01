"""All manuscript figures (Figs. 1-4) and supplementary figures (Figs. S1-S4) of version R11, drawn from the CSV files in results/.
Run after the other scripts: python code/figures_r8.py
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from run_benchmarks import build

OUT = Path(__file__).resolve().parents[1] / 'results'
W = 6.75
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
                     'lines.linewidth': 1.2, 'lines.markersize': 4, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'savefig.dpi': 400, 'pdf.fonttype': 42})
M = {'EC': ('#0067a0', 'o', 'EC'), 'smooth': ('#27865a', 's', 'Continuous Hermite'), 'step': ('#b35e16', '^', 'Midpoint-prismatic')}
M['classic'] = M['step']
CASES = [('cantilever', '(a) Cantilever'), ('portal9', '(b) Gable frame'), ('multistory', '(c) Five-story frame')]


def grid(ax):
    ax.grid(True, which='major', color='#d9d9d9', lw=.5)
    ax.set_axisbelow(True)


def low_legend(fig, ax, n=3):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncols=n)


def geometry():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), layout='constrained', width_ratios=[1.15, 1.15, 1])
    for ax, (case, title) in zip(axes, CASES):
        pts, edges, fixed, loads, _ = build(case)
        p = np.array(pts, float)
        poly = []
        for i, j, h0, h1 in edges:
            v = p[j] - p[i]
            n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
            poly.append([p[i] - n * h0 / 2, p[j] - n * h1 / 2, p[j] + n * h1 / 2, p[i] + n * h0 / 2])
        ax.add_collection(PolyCollection(poly, facecolor='#acc6da', edgecolor='#294963', linewidth=.6))
        ax.plot(p[:, 0], p[:, 1], 'o', ms=1.8, c='#294963')
        for i in fixed:
            if case == 'cantilever':
                ax.add_patch(plt.Rectangle((-.18, -.45), .18, .9, facecolor='none', edgecolor='k', hatch='/////', lw=0))
                ax.plot([0, 0], [-.45, .45], 'k', lw=1.5)
            else:
                s = .04 * np.ptp(p[:, 0]) + .15
                ax.add_patch(plt.Rectangle((p[i, 0] - s, -s * .8), 2 * s, s * .8, facecolor='none', edgecolor='k', hatch='/////', lw=0))
                ax.plot([p[i, 0] - s, p[i, 0] + s], [0, 0], 'k', lw=1.5)
        for i in loads:
            off = .1 if case == 'cantilever' else .2
            ax.annotate('', xy=p[i] + [0, off], xytext=p[i] + [0, off + .75], arrowprops=dict(arrowstyle='-|>', color='#a52533', lw=1.1))
        ax.set_aspect('equal')
        ax.set(title=title, xlabel='x (m)')
    a, b, c = axes
    a.set(xlim=(-.4, 5.5), ylim=(-1.9, 1.9), yticks=[-1, 0, 1], ylabel='y (m)')
    a.text(.12, -.62, 'depth 0.40 m', fontsize=7.5)
    a.text(5.3, -.5, '0.20 m', fontsize=7.5, ha='right')
    a.text(4.85, .75, '10 kN', fontsize=7.5, ha='right', color='#a52533')
    b.set(xlim=(-.8, 6.8), ylim=(-.5, 5.4), xticks=[0, 2, 4, 6])
    b.text(.3, .1, '0.25 m', fontsize=7.5)
    b.text(.42, 2.3, '0.50 m', fontsize=7.5)
    b.text(3, 3.3, '0.25 m', fontsize=7.5, ha='center')
    b.text(3, 4.75, '4 × 100 kN', fontsize=7.5, ha='center', color='#a52533')
    c.set(xlim=(-1.6, 19.6), ylim=(-1.4, 21.5), xticks=[0, 6, 12, 18], yticks=[0, 3.5, 7, 10.5, 14, 17.5])
    c.text(.7, .6, '0.70 m', fontsize=7.5)
    c.text(9, 19, 'column top 0.40 m', fontsize=7.5, ha='center')
    c.text(3, 15.2, '0.35 m', fontsize=7.5, ha='center')
    return fig


def first_frequency():
    d = pd.read_csv(OUT / 'convergence.csv')
    p = pd.read_csv(OUT / 'p_convergence.csv').sort_values('degree').groupby('case').tail(1).set_index('case')
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.5), layout='constrained')
    for ax, (case, title) in zip(axes, CASES):
        for m in ('EC', 'smooth', 'step'):
            q = d[(d.case == case) & (d.method == m) & (d.subdivisions <= 32)].sort_values('active_dofs')
            col, mk, lab = M[m]
            ax.loglog(q.active_dofs, 100 * abs(q.f1_hz / p.loc[case, 'f1_hz'] - 1), marker=mk, c=col, label=lab)
        ax.set(title=title, xlabel='Active DOFs')
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        grid(ax)
    axes[0].set_ylabel('Fundamental frequency error (%)')
    low_legend(fig, axes[0])
    return fig


def quadrature():
    q = pd.read_csv(OUT / 'quadrature.csv')
    fig, ax = plt.subplots(figsize=(4.2, 2.6), layout='constrained')
    for (r, d), mk, ls, c in zip(q.groupby('tip_root_ratio'), 'D^so', ['-', '--', '-.', ':'], ['#a52533', '#b35e16', '#27865a', '#0067a0']):
        ax.semilogy(d.gauss, d.M_relative, marker=mk, ls=ls, c=c, label=f'{r:g}')
    ax.axvline(24, color='#6B6B6B', lw=.8, ls=':')
    ax.text(25, 3e-3, '24 points', color='#6B6B6B', fontsize=7.5)
    ax.set(xlabel='Gauss points (inner and outer)', ylabel='Relative mass-matrix difference')
    grid(ax)
    ax.legend(title='Tip/root depth ratio', title_fontsize=8, loc='upper right')
    return fig


def modal():
    m = pd.read_csv(OUT / 'modal_mac.csv')
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.1), sharex=True, layout='constrained')
    for j, (case, title) in enumerate(CASES):
        for k in ('EC', 'smooth', 'step'):
            r = m[(m.case == case) & (m.method == k) & (m.subdivisions == 4)].sort_values('reference_mode')
            col, mk, lab = M[k]
            axes[0, j].semilogy(r.reference_mode, np.maximum(abs(r.error_percent), 1e-9), marker=mk, c=col, label=lab)
            axes[1, j].semilogy(r.reference_mode, np.maximum(1 - r.MAC, 1e-12), marker=mk, c=col)
        axes[0, j].set_title(title)
        axes[1, j].set(xlabel='Reference mode', xticks=range(1, 7))
        grid(axes[0, j])
        grid(axes[1, j])
    axes[0, 0].set_ylabel('Frequency error (%)')
    axes[1, 0].set_ylabel('1 − MAC')
    low_legend(fig, axes[0, 0])
    return fig


def taper():
    s = pd.read_csv(OUT / 'taper_sweep.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), layout='constrained')
    for k in ('EC', 'smooth', 'step'):
        col, mk, lab = M[k]
        for n, ls in ((1, '-'), (4, '--')):
            z = s[(s.slenderness == 20) & (s.method == k) & (s.subdivisions == n)].sort_values('ratio')
            f = dict(marker=mk, ls=ls, c=col, mfc=col if n == 1 else 'w')
            axes[0].semilogy(z.ratio, abs(z.f1_error_percent), label=f'{lab}, {n} subdivision' + 's' * (n > 1), **f)
            if k != 'EC':
                z = z[z.ratio < 1]
                axes[1].semilogy(z.ratio, abs(z.disp_error_percent), **f)
    axes[0].set(title='(a) Fundamental frequency', xlabel='Tip/root depth ratio', ylabel='Absolute error (%)')
    axes[1].set(title='(b) Tip displacement', xlabel='Tip/root depth ratio', ylabel='Absolute error (%)', xlim=axes[0].get_xlim())
    for a in axes:
        grid(a)
    low_legend(fig, axes[0])
    return fig


def cost():
    s = pd.read_csv(OUT / 'timing_r7.csv')
    s = s[(s.residual <= 1e-6) & s.error_percent.notna()]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.6), sharey='col', layout='constrained')
    for j, (case, title) in enumerate(CASES):
        for k in ('EC', 'smooth', 'classic'):
            q = s[(s.case == case) & (s.method == k)].sort_values('active_dofs')
            col, mk, lab = M[k]
            z = dict(EC=dict(zorder=5, ms=3.2), smooth=dict(zorder=3, ms=5.5), classic=dict(zorder=4))[k]
            axes[0, j].loglog(q.active_dofs, q.error_percent, marker=mk, c=col, label=lab, **z)
            axes[1, j].errorbar(q.median_ms, q.error_percent, xerr=[q.median_ms - q.q25_ms, q.q75_ms - q.median_ms],
                                marker=mk, c=col, elinewidth=.8)
            axes[1, j].set_xscale('log')
        axes[0, j].set(title=title, xlabel='Active DOFs')
        axes[0, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[1, j].set_xlabel('Median wall time (ms)')
        # Limit the logarithmic time axis to the range of all plotted IQRs plus a small margin.
        sc = s[s.case == case]
        lo, hi = sc.q25_ms.min()/1.12, sc.q75_ms.max()*1.12
        axes[1, j].set_xlim(lo, hi)
        t = [x for x in (1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= x <= hi]
        axes[1, j].set_xticks(t, [str(x) for x in t])
        axes[1, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for a in axes[:, j]:
            a.axhline(.1, color='#6B6B6B', lw=.8, ls=':')
            grid(a)
    for a in axes[:, 0]:
        a.set_ylabel('Max. first-six error (%)')
    low_legend(fig, axes[0, 0])
    return fig


def static():
    d = pd.read_csv(OUT / 'static_comparison_r6.csv')
    d = d[d.quantity.str.contains('deflection')]
    fig, ax = plt.subplots(figsize=(4.6, 2.8), layout='constrained')
    for (k, lab), mk, ls, c in zip([('thesis_portal', 'Portal, ridge'), ('thesis_haunch_point', 'Haunched beam, point loads'),
                                    ('thesis_haunch_mixed', 'Haunched beam, mixed loads'), ('cantilever_udl', 'Cantilever, uniform load')],
                                   'os^D', ['-', '--', '-.', ':'], ['#0067a0', '#b35e16', '#27865a', '#a52533']):
        q = d[d.case == k]
        ax.loglog(q.subdivisions, abs(q.difference_percent), marker=mk, ls=ls, c=c, label=lab)
    ax.set(xlabel='Subdivisions per geometry/load segment', ylabel='Deflection difference from EC (%)')
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200], ['1', '2', '5', '10', '20', '50', '100', '200'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(1e-4, 1e2)
    grid(ax)
    ax.legend(loc='upper right')
    return fig


def shear():
    d = pd.read_csv(OUT / 'shear_rotary_r4.csv')
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), layout='constrained')
    for s, mk, ls, c in ((10, 'o', '-', '#0067a0'), (12.5, 'D', '-', '#a52533'), (20, 's', '--', '#b35e16'), (40, '^', ':', '#27865a')):
        q = d[(d.slenderness == s) & (d.depth_ratio == .5)]
        axes[0].plot(q['mode'], q.total_reduction_percent, marker=mk, ls=ls, c=c, label=f'L/h$_0$ = {s:g}')
        q = d[(d.slenderness == s) & (d['mode'] == 1)].sort_values('depth_ratio')
        axes[1].plot(q.depth_ratio, q.shear_static_percent, marker=mk, ls=ls, c=c)
    axes[0].set(title='(a) Depth ratio 0.50', xlabel='Ordered frequency index', ylabel='Frequency reduction (%)', xticks=range(1, 7))
    axes[1].set(title='(b) Static tip load', xlabel='Tip/root depth ratio', ylabel='Shear/bending deflection (%)', ylim=(0, None))
    for a in axes:
        grid(a)
    low_legend(fig, axes[0], 4)
    return fig


FIGURES = {'fig1_geometry': geometry, 'fig2_first_frequency': first_frequency, 'fig3_taper': taper, 'fig4_cost': cost,
           'figS1_quadrature': quadrature, 'figS2_modal': modal, 'figS3_static': static, 'figS4_shear': shear}


def main():
    figs = {}
    for name, make in FIGURES.items():
        figs[name] = make()
        figs[name].savefig(OUT / f'{name}.png')
        figs[name].savefig(OUT / f"{name}.pdf")
    return figs


if __name__ == '__main__':
    main()
