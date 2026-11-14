import { homedir } from 'node:os';
import { dirname, join, posix, win32 } from 'node:path';
import { fileURLToPath } from 'node:url';

export const projectRoot = dirname(dirname(fileURLToPath(import.meta.url)));
export const localRoot = join(projectRoot, '.local');

export function resolveGamePaths({ gameDir = process.env.DST_GAME_DIR, platform = process.platform } = {}) {
  if (platform !== 'darwin' && platform !== 'win32') {
    throw new Error(`Unsupported platform: ${platform}. This launcher supports macOS and Windows.`);
  }
  const paths = platform === 'win32' ? win32 : posix;
  const defaultDir = platform === 'win32'
    ? win32.join(process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)', 'Steam', 'steamapps', 'common', "Don't Starve Together")
    : posix.join(homedir(), 'Library/Application Support/Steam/steamapps/common', "Don't Starve Together");
  const installDir = paths.resolve(gameDir ?? defaultDir);
  const contentsDir = platform === 'darwin'
    ? paths.join(installDir, 'dontstarve_steam.app', 'Contents')
    : installDir;
  const serverCwd = paths.join(contentsDir, platform === 'darwin' ? 'MacOS' : 'bin64');
  return {
    gameDir: installDir,
    contentsDir,
    modsDir: paths.join(contentsDir, 'mods'),
    serverExecutable: paths.join(serverCwd, platform === 'darwin'
      ? 'dontstarve_dedicated_server_nullrenderer'
      : 'dontstarve_dedicated_server_nullrenderer_x64.exe'),
    serverCwd,
  };
}

export function gameContents(options) {
  return resolveGamePaths(options).contentsDir;
}
