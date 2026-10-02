import fs from 'node:fs';
import path from 'node:path';

const DEFAULTS = {
  host: '127.0.0.1',
  port: 8787,
  dataDir: './data',
  // Hinter Caddy/Tailscale: true, damit X-Forwarded-For für das Login-Limit gilt
  trustProxy: false,
  // true, sobald das Panel über HTTPS erreichbar ist (Cookie nur über HTTPS)
  secureCookies: false,
  sessionDays: 30,
  passwordHash: '',
  sessionSecret: '',
  projects: [],
  claude: {
    bin: 'claude',
    model: null,
    permissionMode: 'acceptEdits',
    allowedTools: [],
    disallowedTools: [],
    appendSystemPrompt: '',
    timeoutMinutes: 30,
  },
  git: {
    autoCommit: false,
    autoPush: false,
  },
  maxConcurrentJobs: 1,
};

export function loadConfig(file = process.env.CLAUDE_PANEL_CONFIG || './config.json') {
  const abs = path.resolve(file);
  if (!fs.existsSync(abs)) {
    throw new Error(`Konfiguration nicht gefunden: ${abs} (siehe config.example.json)`);
  }
  const raw = JSON.parse(fs.readFileSync(abs, 'utf8'));
  const cfg = {
    ...DEFAULTS,
    ...raw,
    claude: { ...DEFAULTS.claude, ...(raw.claude || {}) },
    git: { ...DEFAULTS.git, ...(raw.git || {}) },
  };
  cfg.dataDir = path.resolve(path.dirname(abs), cfg.dataDir);
  validate(cfg);
  return cfg;
}

function validate(cfg) {
  if (!cfg.passwordHash.startsWith('scrypt$')) {
    throw new Error('passwordHash fehlt – mit "npm run hash-password" erzeugen');
  }
  if (!cfg.sessionSecret || cfg.sessionSecret.length < 32) {
    throw new Error('sessionSecret muss mindestens 32 Zeichen lang sein');
  }
  if (!Array.isArray(cfg.projects) || cfg.projects.length === 0) {
    throw new Error('Mindestens ein Projekt in "projects" eintragen');
  }
  const ids = new Set();
  for (const p of cfg.projects) {
    if (!/^[a-z0-9-]+$/.test(p.id || '')) throw new Error(`Ungültige Projekt-ID: ${p.id}`);
    if (ids.has(p.id)) throw new Error(`Doppelte Projekt-ID: ${p.id}`);
    ids.add(p.id);
    if (!path.isAbsolute(p.path || '')) throw new Error(`Projekt ${p.id}: "path" muss absolut sein`);
    if (!fs.existsSync(p.path)) throw new Error(`Projekt ${p.id}: Ordner ${p.path} existiert nicht`);
    p.name ||= p.id;
  }
}
