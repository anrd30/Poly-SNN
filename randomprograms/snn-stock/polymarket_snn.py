"""
Polymarket SNN Analyzer
========================
Applies a multi-neuron Spiking Neural Network (Leaky Integrate-and-Fire)
to Polymarket prediction market probability streams.

Detects momentum shifts in crowd consensus — moments when collective
belief about real-world events is changing rapidly enough to trigger
neural spikes.

APIs Used (both public, no auth required):
  - Gamma API:  https://gamma-api.polymarket.com  (market discovery)
  - CLOB API:   https://clob.polymarket.com        (price history)
"""

import ssl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from urllib3.util.ssl_ import create_urllib3_context
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import sys
import time
import warnings
import urllib3

# Suppress SSL warnings (Polymarket's API triggers them on some networks)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ─────────────────────────────────────────────────────────
# 1. POLYMARKET API LAYER
# ─────────────────────────────────────────────────────────

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API  = "https://clob.polymarket.com"


class _TLSAdapter(HTTPAdapter):
    """
    Custom HTTPS adapter with relaxed TLS settings.
    Some ISPs/networks drop SSL connections to polymarket.com;
    this adapter uses a permissive cipher configuration to work around it.
    """
    def __init__(self, *args, **kwargs):
        self.retries_config = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
        )
        super().__init__(max_retries=self.retries_config, *args, **kwargs)

    def init_poolmanager(self, *args, **kwargs):
        ctx = create_urllib3_context()
        ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def _get(url, params=None, timeout=20):
    """Make a GET request using the TLS adapter."""
    session = requests.Session()
    session.mount("https://", _TLSAdapter())
    resp = session.get(url, params=params, timeout=timeout, verify=False)
    resp.raise_for_status()
    return resp


def fetch_active_events(limit=15):
    """Fetch trending active events from the Gamma API."""
    url = f"{GAMMA_API}/events"
    params = {
        "active": "true",
        "closed": "false",
        "limit": limit,
        "order": "volume24hr",
        "ascending": "false",
    }
    print("🔍 Fetching active prediction markets from Polymarket...")
    resp = _get(url, params=params)
    events = resp.json()

    # Filter to events that have valid CLOB token IDs
    valid = []
    for ev in events:
        markets = ev.get("markets", [])
        for m in markets:
            tokens_raw = m.get("clobTokenIds")
            if tokens_raw:
                # clobTokenIds can be a JSON string or list
                if isinstance(tokens_raw, str):
                    import json
                    try:
                        tokens = json.loads(tokens_raw)
                    except json.JSONDecodeError:
                        tokens = [tokens_raw]
                else:
                    tokens = tokens_raw

                if tokens:
                    valid.append({
                        "title": ev.get("title", m.get("question", "Unknown")),
                        "question": m.get("question", ev.get("title", "Unknown")),
                        "token_id": tokens[0],  # "Yes" outcome token
                        "current_price": m.get("outcomePrices"),
                        "volume": m.get("volume", "0"),
                        "slug": ev.get("slug", ""),
                    })
        if len(valid) >= limit:
            break

    return valid[:limit]


def fetch_price_history(token_id, fidelity=60):
    """
    Fetch probability timeseries from the CLOB API.
    fidelity = data granularity in minutes (60 = hourly datapoints).
    """
    url = f"{CLOB_API}/prices-history"
    params = {
        "market": token_id,
        "interval": "all",
        "fidelity": fidelity,
    }
    print(f"📊 Fetching price history (token: {token_id[:12]}...)...")
    resp = _get(url, params=params)
    data = resp.json()
    history = data.get("history", [])

    if not history:
        return None, None

    timestamps = [datetime.fromtimestamp(int(h["t"])) for h in history]
    prices = np.array([float(h["p"]) for h in history])
    return timestamps, prices


# ─────────────────────────────────────────────────────────
# 2. MULTI-NEURON LIF SPIKING NEURAL NETWORK (v2)
#    - Direction detection (bullish vs bearish populations)
#    - Auto-calibrating thresholds per market volatility
# ─────────────────────────────────────────────────────────

class LIFNeuron:
    """Leaky Integrate-and-Fire neuron for detecting momentum shifts."""

    def __init__(self, name, tau, threshold, color):
        self.name = name
        self.tau = tau
        self.threshold = threshold
        self.color = color
        self.reset()

    def reset(self):
        self.v = 0.0
        self.v_history = []
        self.spike_times = []

    def step(self, current, t):
        """Process one timestep of input current."""
        self.v = self.v + (-self.v / self.tau + current)
        self.v = max(self.v, 0.0)

        fired = False
        if self.v >= self.threshold:
            self.spike_times.append(t)
            self.v = 0.05
            fired = True

        self.v_history.append(self.v)
        return fired


def auto_calibrate(prices):
    """
    Compute adaptive thresholds based on the market's own volatility.
    A quiet market gets LOW thresholds, a wild market gets HIGH ones.
    This prevents 179 critical shifts on extremely volatile markets.
    """
    dp = np.abs(np.diff(prices)) * 100
    if len(dp) == 0:
        return 0.3, 0.5, 0.8

    median_vol = np.median(dp)
    std_vol = np.std(dp)

    fast_thresh   = max(median_vol + 0.5 * std_vol, 0.05)
    medium_thresh = max(median_vol + 1.5 * std_vol, 0.10)
    slow_thresh   = max(median_vol + 3.0 * std_vol, 0.20)

    return fast_thresh, medium_thresh, slow_thresh


def build_snn(prices=None):
    """
    Build a 6-neuron SNN: 3 BULLISH (UP) + 3 BEARISH (DOWN).
    Thresholds auto-calibrate to the market's volatility if prices given.
    """
    if prices is not None:
        ft, mt, st = auto_calibrate(prices)
        print(f"   Auto-calibrated thresholds: Fast={ft:.3f}, Med={mt:.3f}, Slow={st:.3f}")
    else:
        ft, mt, st = 0.3, 0.5, 0.8

    bullish = [
        LIFNeuron("FAST ^",    tau=3.0,  threshold=ft, color="#2ECC71"),
        LIFNeuron("MEDIUM ^",  tau=8.0,  threshold=mt, color="#27AE60"),
        LIFNeuron("SLOW ^",    tau=15.0, threshold=st, color="#1E8449"),
    ]
    bearish = [
        LIFNeuron("FAST v",    tau=3.0,  threshold=ft, color="#FF6B6B"),
        LIFNeuron("MEDIUM v",  tau=8.0,  threshold=mt, color="#E74C3C"),
        LIFNeuron("SLOW v",    tau=15.0, threshold=st, color="#C0392B"),
    ]
    return bullish, bearish


def run_snn(prices, bullish, bearish):
    """
    Feed probability changes through two separate neuron populations.
    Bullish neurons receive POSITIVE changes (crowd getting optimistic).
    Bearish neurons receive NEGATIVE changes (crowd panicking).
    """
    raw_dp = np.diff(prices) * 100

    dp_up   = np.maximum(raw_dp, 0)
    dp_down = np.abs(np.minimum(raw_dp, 0))

    for n in bullish + bearish:
        n.reset()

    for t in range(len(raw_dp)):
        for neuron in bullish:
            neuron.step(dp_up[t], t)
        for neuron in bearish:
            neuron.step(dp_down[t], t)

    bullish_consensus = find_consensus(bullish, window=5)
    bearish_consensus = find_consensus(bearish, window=5)

    return raw_dp, bullish_consensus, bearish_consensus


def find_consensus(neurons, window=5):
    """
    Find timesteps where ALL neurons in a population fire within a short window.
    These are 'Critical Momentum Shifts'.
    """
    if any(len(n.spike_times) == 0 for n in neurons):
        return []

    consensus = []
    for t_fast in neurons[0].spike_times:
        medium_near = any(abs(t_med - t_fast) <= window
                         for t_med in neurons[1].spike_times)
        slow_near = any(abs(t_slow - t_fast) <= window
                        for t_slow in neurons[2].spike_times)
        if medium_near and slow_near:
            consensus.append(t_fast)

    return consensus


# ─────────────────────────────────────────────────────────
# 3. VISUALIZATION
# ─────────────────────────────────────────────────────────

def visualize(timestamps, prices, raw_dp, bullish, bearish,
              bull_consensus, bear_consensus, market_title):
    """Create a 4-panel directional SNN visualization."""

    ts_dp = timestamps[1:]
    all_neurons = bullish + bearish

    fig, axes = plt.subplots(4, 1, figsize=(16, 14), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1.5, 2, 1]})
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='#e0e0e0')
        for spine in ax.spines.values():
            spine.set_color('#333366')

    # ── Panel 1: Probability + directional spike markers ──
    ax1 = axes[0]
    ax1.plot(timestamps, prices, color='#e0e0e0', linewidth=1.5,
             alpha=0.9, label='Probability')
    ax1.fill_between(timestamps, prices, alpha=0.15, color='#4ECDC4')

    # Bullish spikes (green markers, triangle up)
    for neuron in bullish:
        if neuron.spike_times:
            spike_ts = [ts_dp[t] for t in neuron.spike_times if t < len(ts_dp)]
            spike_ps = [prices[t+1] for t in neuron.spike_times if t < len(ts_dp)]
            ax1.scatter(spike_ts, spike_ps, color=neuron.color,
                       s=40, zorder=5, alpha=0.7, marker='^',
                       label=f'{neuron.name}' if 'FAST' in neuron.name else '')

    # Bearish spikes (red markers, triangle down)
    for neuron in bearish:
        if neuron.spike_times:
            spike_ts = [ts_dp[t] for t in neuron.spike_times if t < len(ts_dp)]
            spike_ps = [prices[t+1] for t in neuron.spike_times if t < len(ts_dp)]
            ax1.scatter(spike_ts, spike_ps, color=neuron.color,
                       s=40, zorder=5, alpha=0.7, marker='v',
                       label=f'{neuron.name}' if 'FAST' in neuron.name else '')

    # Bullish consensus (green stars)
    if bull_consensus:
        cons_ts = [ts_dp[t] for t in bull_consensus if t < len(ts_dp)]
        cons_ps = [prices[t+1] for t in bull_consensus if t < len(ts_dp)]
        ax1.scatter(cons_ts, cons_ps, color='#2ECC71', s=200,
                   marker='*', zorder=6, label='BULLISH SURGE',
                   edgecolors='white', linewidths=0.5)

    # Bearish consensus (red stars)
    if bear_consensus:
        cons_ts = [ts_dp[t] for t in bear_consensus if t < len(ts_dp)]
        cons_ps = [prices[t+1] for t in bear_consensus if t < len(ts_dp)]
        ax1.scatter(cons_ts, cons_ps, color='#E74C3C', s=200,
                   marker='*', zorder=6, label='BEARISH CRASH',
                   edgecolors='white', linewidths=0.5)

    ax1.set_ylabel('Probability ($)', color='#e0e0e0', fontsize=12)
    ax1.set_title(f'SNN v2 Analysis: {market_title}', color='#e0e0e0',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='upper left', fontsize=8, facecolor='#16213e',
               edgecolor='#333366', labelcolor='#e0e0e0', ncol=2)
    ax1.set_ylim(-0.05, 1.05)

    # ── Panel 2: Signed rate of change (green=up, red=down) ──
    ax2 = axes[1]
    colors_dp = ['#2ECC71' if v >= 0 else '#E74C3C' for v in raw_dp]
    ax2.bar(ts_dp, raw_dp, color=colors_dp, alpha=0.7, width=0.02)
    ax2.axhline(y=0, color='#e0e0e0', linewidth=0.5, alpha=0.5)
    ax2.set_ylabel('Rate of Change', color='#e0e0e0', fontsize=10)

    # ── Panel 3: Membrane voltage traces (bullish top, bearish bottom) ──
    ax3 = axes[2]
    for neuron in bullish:
        ax3.plot(ts_dp[:len(neuron.v_history)], neuron.v_history,
                color=neuron.color, linewidth=1.0, alpha=0.8,
                label=f'{neuron.name} (t={neuron.tau})')
    for neuron in bearish:
        neg_v = [-v for v in neuron.v_history]  # Plot bearish as negative
        ax3.plot(ts_dp[:len(neg_v)], neg_v,
                color=neuron.color, linewidth=1.0, alpha=0.8,
                label=f'{neuron.name} (t={neuron.tau})')
    ax3.axhline(y=0, color='#e0e0e0', linewidth=0.5, alpha=0.3)
    ax3.set_ylabel('Voltage (bull+/bear-)', color='#e0e0e0', fontsize=10)
    ax3.legend(loc='upper left', fontsize=7, facecolor='#16213e',
               edgecolor='#333366', labelcolor='#e0e0e0', ncol=2)

    # ── Panel 4: Dual spike raster ──
    ax4 = axes[3]
    raster_neurons = bullish + bearish
    for i, neuron in enumerate(raster_neurons):
        if neuron.spike_times:
            spike_ts = [ts_dp[t] for t in neuron.spike_times if t < len(ts_dp)]
            ax4.eventplot([spike_ts], lineoffsets=i, linelengths=0.8,
                         colors=[neuron.color], linewidths=2)

    ax4.set_yticks(range(len(raster_neurons)))
    ax4.set_yticklabels([n.name for n in raster_neurons], fontsize=8, color='#e0e0e0')
    ax4.set_ylabel('Neuron', color='#e0e0e0', fontsize=10)
    ax4.set_xlabel('Time', color='#e0e0e0', fontsize=12)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.08)

    save_path = "polymarket_snn_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print(f"\n💾 Plot saved to: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────────────────

def print_summary(bullish, bearish, bull_consensus, bear_consensus, market_title):
    """Print directional analysis summary."""
    print("\n" + "═" * 60)
    print(f"  SNN v2 ANALYSIS SUMMARY")
    print(f"  Market: {market_title}")
    print("═" * 60)

    print("  BULLISH (crowd getting optimistic):")
    for neuron in bullish:
        n_spikes = len(neuron.spike_times)
        bar = "█" * min(n_spikes, 30)
        print(f"    {neuron.name:12s} | {n_spikes:4d} spikes | {bar}")

    print("  BEARISH (crowd panicking):")
    for neuron in bearish:
        n_spikes = len(neuron.spike_times)
        bar = "█" * min(n_spikes, 30)
        print(f"    {neuron.name:12s} | {n_spikes:4d} spikes | {bar}")

    print("─" * 60)
    nb = len(bull_consensus)
    ns = len(bear_consensus)

    if nb > 0:
        print(f"  >> BULLISH SURGES:  {nb} (all 3 UP neurons fired in sync)")
    if ns > 0:
        print(f"  >> BEARISH CRASHES: {ns} (all 3 DOWN neurons fired in sync)")
    if nb == 0 and ns == 0:
        print(f"  >> No critical shifts detected. Market is stable.")

    # Overall sentiment
    if nb > ns * 2:
        print(f"  >> SIGNAL: Strong upward momentum!")
    elif ns > nb * 2:
        print(f"  >> SIGNAL: Strong downward momentum!")
    elif nb > 0 and ns > 0:
        print(f"  >> SIGNAL: Market is contested — belief is shifting both ways.")
    print("═" * 60)


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Polymarket x Spiking Neural Network Analyzer (v2)    ║")
    print("║   Directional momentum detection + auto-calibration    ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    # Step 1: Fetch active markets
    try:
        events = fetch_active_events(limit=15)
    except requests.RequestException as e:
        print(f"❌ Failed to connect to Polymarket API: {e}")
        sys.exit(1)

    if not events:
        print("❌ No active markets found with valid token IDs.")
        sys.exit(1)

    # Step 2: Let user pick a market
    print(f"\n{'─'*60}")
    print(f"  Active Prediction Markets (by 24h volume)")
    print(f"{'─'*60}")
    for i, ev in enumerate(events):
        price_str = ""
        if ev["current_price"]:
            try:
                import json
                p = json.loads(ev["current_price"]) if isinstance(ev["current_price"], str) else ev["current_price"]
                if isinstance(p, list) and len(p) > 0:
                    price_str = f" | Yes: ${float(p[0]):.2f}"
            except (json.JSONDecodeError, ValueError, IndexError):
                pass
        print(f"  [{i+1:2d}] {ev['question'][:65]}{price_str}")

    print(f"{'─'*60}")

    while True:
        try:
            choice = input("\nSelect a market to analyze (1-{}): ".format(len(events)))
            idx = int(choice) - 1
            if 0 <= idx < len(events):
                break
            print("   Invalid choice, try again.")
        except (ValueError, EOFError):
            print("   Please enter a number.")

    selected = events[idx]
    print(f"\n>> Selected: {selected['question']}")

    # Step 3: Fetch price history
    try:
        timestamps, prices = fetch_price_history(selected["token_id"])
    except requests.RequestException as e:
        print(f"❌ Failed to fetch price history: {e}")
        sys.exit(1)

    if timestamps is None or len(prices) < 10:
        print("❌ Insufficient price history for this market.")
        print("   Try a market that's been active longer.")
        sys.exit(1)

    print(f"   Got {len(prices)} data points")
    print(f"   From: {timestamps[0].strftime('%Y-%m-%d %H:%M')}")
    print(f"   To:   {timestamps[-1].strftime('%Y-%m-%d %H:%M')}")
    print(f"   Range: ${prices.min():.3f} - ${prices.max():.3f}")

    # Step 4: Build & Run the SNN (auto-calibrated)
    print("\n   Building SNN v2 (directional + auto-calibrated)...")
    bullish, bearish = build_snn(prices=prices)
    raw_dp, bull_consensus, bear_consensus = run_snn(prices, bullish, bearish)

    # Step 5: Results
    print_summary(bullish, bearish, bull_consensus, bear_consensus, selected["question"])

    # Step 6: Visualize
    print("\n   Generating visualization...")
    visualize(timestamps, prices, raw_dp, bullish, bearish,
              bull_consensus, bear_consensus, selected["question"])

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()

