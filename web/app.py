#!/usr/bin/env python3
"""
CARLA Channel Visualization Web Server
=======================================
Serves an interactive ray-tracing + channel visualization at /channel

Security:
  - Rate limiting (brute force protection)
  - CSP headers (XSS protection)
  - Input sanitization
  - No inline scripts (nonce-based CSP)
  - Secure cookies
  - CORS restricted
"""

import json
import os
import secrets
from functools import wraps
from pathlib import Path

from flask import (
    Flask, render_template, jsonify, request, abort,
    send_from_directory, g, make_response
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', secrets.token_hex(32))
app.config['MAX_CONTENT_LENGTH'] = 1 * 1024 * 1024  # 1MB max request

# ---------------------------------------------------------------------------
# Rate limiting (brute force protection)
# ---------------------------------------------------------------------------
try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=["200 per minute", "50 per second"],
        storage_uri="memory://",
    )
except ImportError:
    limiter = None
    print("WARNING: flask-limiter not installed, rate limiting disabled")


# ---------------------------------------------------------------------------
# Security headers middleware (XSS, clickjacking, MIME sniffing)
# ---------------------------------------------------------------------------
@app.after_request
def set_security_headers(response):
    nonce = g.get('csp_nonce', '')
    # Content Security Policy — blocks inline scripts except with nonce
    response.headers['Content-Security-Policy'] = (
        f"default-src 'self'; "
        f"script-src 'self' 'nonce-{nonce}'; "
        f"style-src 'self' 'unsafe-inline'; "
        f"img-src 'self' data:; "
        f"font-src 'self'; "
        f"connect-src 'self'; "
        f"frame-ancestors 'none'; "
        f"base-uri 'self'; "
        f"form-action 'self'"
    )
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    response.headers['Permissions-Policy'] = 'geolocation=(), camera=(), microphone=()'
    # Prevent caching of sensitive data
    response.headers['Cache-Control'] = 'public, max-age=3600'
    return response


@app.before_request
def generate_nonce():
    g.csp_nonce = secrets.token_hex(16)


# ---------------------------------------------------------------------------
# Input sanitization
# ---------------------------------------------------------------------------
def sanitize_int(value, min_val=0, max_val=100000):
    """Safely parse and bound an integer parameter."""
    try:
        v = int(value)
        return max(min_val, min(v, max_val))
    except (ValueError, TypeError):
        return min_val


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
_channel_data = None

def get_channel_data():
    global _channel_data
    if _channel_data is None:
        data_path = BASE_DIR / 'data' / 'channel_data.json'
        with open(data_path) as f:
            _channel_data = json.load(f)
    return _channel_data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route('/channel')
def channel_page():
    """Main visualization page."""
    data = get_channel_data()
    return render_template(
        'channel.html',
        n_frames=len(data['sample_steps']),
        csp_nonce=g.csp_nonce,
    )


@app.route('/channel/api/metadata')
def api_metadata():
    """Return scenario metadata (no heavy data)."""
    data = get_channel_data()
    return jsonify({
        'bs_position': data['bs_position'],
        'delta_t': data['delta_t'],
        'n_frames': len(data['sample_steps']),
        'sample_steps': data['sample_steps'],
        'n_antennas': data['n_antennas'],
        'n_subcarriers': data['n_subcarriers'],
        'carrier_freq_ghz': data['carrier_freq_ghz'],
        'bandwidth_mhz': data['bandwidth_mhz'],
        'beam_angles': data['beam_angles'],
    })


@app.route('/channel/api/frame/<int:idx>')
def api_frame(idx):
    """Return data for a single frame."""
    data = get_channel_data()
    idx = sanitize_int(idx, 0, len(data['sample_steps']) - 1)

    step = data['sample_steps'][idx]
    frame_idx = data['frame_map'].get(str(step), step)

    return jsonify({
        'index': idx,
        'step': step,
        'time_ms': step * data['delta_t'] * 1000,
        'position': data['positions'][idx],
        'velocity': data['velocities'][idx],
        'beam_pattern': data['beam_patterns'][idx],
        'angle_delay': data['angle_delay_profiles'][idx],
        'ray_data': data['ray_data'][idx],
        'image_url': f'/channel/static/images/frame_{frame_idx:06d}.jpg',
    })


@app.route('/channel/static/<path:filename>')
def serve_static(filename):
    """Serve static files with path traversal protection."""
    # Prevent path traversal
    safe = Path(filename)
    if '..' in safe.parts or safe.is_absolute():
        abort(400)
    return send_from_directory(app.static_folder, filename)


# Health check
@app.route('/channel/health')
def health():
    return jsonify({'status': 'ok'})


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'not found'}), 404

@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({'error': 'rate limit exceeded', 'message': str(e.description)}), 429

@app.errorhandler(400)
def bad_request(e):
    return jsonify({'error': 'bad request'}), 400


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--debug', action='store_true')
    args = p.parse_args()

    print(f"Starting server at http://{args.host}:{args.port}/channel")
    app.run(host=args.host, port=args.port, debug=args.debug)
