const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'www');

const EXCLUDED_DIRS = new Set([
  '.git',
  '.github',
  '.gradle',
  'node_modules',
  'android',
  'www',
  'scripts',
  '__pycache__',
  'gradle-8.2'
]);

const EXCLUDED_FILES = new Set([
  'package.json',
  'package-lock.json',
  'capacitor.config.json',
  'CNAME',
  'sitemap.xml'
]);

const ALLOWED_EXTS = new Set([
  '.html',
  '.css',
  '.js',
  '.json',
  '.png',
  '.jpg',
  '.jpeg',
  '.gif',
  '.svg',
  '.ico',
  '.webp',
  '.woff',
  '.woff2',
  '.ttf',
  '.txt'
]);

function copyDir(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);

    if (entry.isDirectory()) {
      if (EXCLUDED_DIRS.has(entry.name)) continue;
      copyDir(srcPath, destPath);
    } else if (entry.isFile()) {
      if (EXCLUDED_FILES.has(entry.name)) continue;
      const ext = path.extname(entry.name).toLowerCase();
      if (!ALLOWED_EXTS.has(ext)) continue;
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

fs.rmSync(OUT, { recursive: true, force: true });
copyDir(ROOT, OUT);
console.log(`Built web assets into ${OUT}`);
