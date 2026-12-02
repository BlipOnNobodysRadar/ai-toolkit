import { createHash } from 'crypto';
import path from 'path';
import { canonicalFolderPath } from './resources';

// Shared with toolkit/save_root_lease.py. The SQLite operation lock lives outside the save root, so deletion cannot
// unlink the lock and let another writer acquire a replacement. Never remove these files to "clear" a busy owner.
export const writerLeasePath = (folder: string, platform: string = process.platform): string => {
  const canonical = canonicalFolderPath(folder, platform);
  const key = createHash('sha256').update(canonical, 'utf8').digest('hex');
  const paths = platform === 'win32' ? path.win32 : path.posix;
  return paths.join(paths.dirname(canonical), '.aitk_locks', `writer.${key}.lock`);
};
