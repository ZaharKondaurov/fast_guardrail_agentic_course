"""Pack, verify or restore the separate operator trace archive (stdlib only)."""

import argparse
import hashlib
import os
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checksum_path(archive):
    return archive.with_name(archive.name + '.sha256')


def members(zipped):
    """Reject paths outside traces/, duplicate entries and special files."""
    seen = set()
    for member in zipped.infolist():
        path = PurePosixPath(member.filename)
        if (path.is_absolute() or '..' in path.parts or '\\' in member.filename
                or not path.parts or path.parts[0] != 'traces'
                or (len(path.parts) == 1 and not member.is_dir())
                or path in seen):
            raise ValueError(f'Unsafe or duplicate ZIP path: {member.filename}')
        mode = member.external_attr >> 16
        if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError(f'Unsupported ZIP file type: {member.filename}')
        seen.add(path)
        yield member


def verify(archive):
    sidecar = checksum_path(archive)
    if sidecar.exists():
        expected = sidecar.read_text(encoding='ascii').split()[0]
        if sha256(archive) != expected:
            raise ValueError('Archive SHA-256 does not match the .sha256 file')
    with ZipFile(archive) as zipped:
        entries = list(members(zipped))
        failed = zipped.testzip()
        if failed:
            raise ValueError(f'ZIP CRC check failed: {failed}')
    count = sum(not entry.is_dir() for entry in entries)
    print(f'Verified: {archive} ({count} files)', flush=True)


def pack(source, archive):
    source = source.resolve()
    archive = archive.absolute()
    if not source.is_dir():
        raise ValueError(f'Trace directory does not exist: {source}')
    if archive.resolve().is_relative_to(source):
        raise ValueError('Place the archive outside the source directory')
    if archive.exists() or checksum_path(archive).exists():
        raise ValueError('Archive or checksum already exists; choose a new archive path')
    paths = sorted(source.rglob('*'))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError('Trace directory must contain regular files and directories only')
    archive.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=archive.name + '.', suffix='.tmp',
                                                 dir=archive.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        files = [path for path in paths if path.is_file()]
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=6,
                     allowZip64=True) as zipped:
            for number, path in enumerate(files, 1):
                zipped.write(path, (Path('traces') / path.relative_to(source)).as_posix())
                if number % 1000 == 0:
                    print(f'Packed {number}/{len(files)} files', flush=True)
        verify(temporary)
        digest = sha256(temporary)
        # Hard-link publication refuses to replace an archive created concurrently.
        os.link(temporary, archive)
        checksum_path(archive).write_text(f'{digest}  {archive.name}\n', encoding='ascii')
        print(f'Archive: {archive} ({archive.stat().st_size / 2**20:.1f} MiB)', flush=True)
        print(f'SHA-256: {digest}', flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def unpack(archive, destination):
    destination = destination.resolve()
    target = destination / 'traces'
    if target.exists() or target.is_symlink():
        raise ValueError(f'Refusing to overwrite existing trace directory: {target}')
    verify(archive)
    destination.mkdir(parents=True, exist_ok=True)
    # Extract privately first; failed extraction leaves no partial traces/ tree.
    with tempfile.TemporaryDirectory(prefix='.unpack-traces-', dir=destination) as temporary:
        with ZipFile(archive) as zipped:
            for member in members(zipped):
                path = Path(temporary).joinpath(*PurePosixPath(member.filename).parts)
                if member.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, path.open('xb') as output:
                    shutil.copyfileobj(source, output)
                mode = (member.external_attr >> 16) & 0o777
                if mode:
                    path.chmod(mode)
        restored = Path(temporary) / 'traces'
        restored.mkdir(exist_ok=True)
        restored.rename(target)
    print(f'Restored: {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pack', 'verify', 'unpack'])
    parser.add_argument('--archive', type=Path, default=ROOT / 'traces.zip')
    parser.add_argument('--source', type=Path, default=ROOT / 'traces')
    parser.add_argument('--destination', type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        if args.action == 'pack':
            pack(args.source, args.archive)
        elif args.action == 'verify':
            verify(args.archive)
        else:
            unpack(args.archive, args.destination)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
