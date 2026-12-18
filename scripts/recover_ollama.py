"""Archive a quarantine only with its owner gone and the Ollama port closed.

Run outside Codex after quitting the local Ollama server. No process is stopped.
Windows recovery also requires independent process and TCP inventories. A socket
timeout is inconclusive, never proof of shutdown. Neither tags nor /api/ps proves
that a generation has been cancelled.
"""
import argparse
import ctypes
import csv
import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from local_rag import OllamaLocal, archive_pending

WINDOWS = os.name == 'nt'


def windows_inventory(port):
    """Unfiltered OS inventories; missing/failed/unparseable output fails closed."""
    def run(name, args):
        executable = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', name + '.exe')
        result = subprocess.run([executable, *args], capture_output=True, text=True,
                                timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode or result.stderr.strip():
            raise RuntimeError(f'{name} unavailable: {(result.stderr or result.stdout).strip()[:160]}')
        return result.stdout

    tcp = run('netstat', ['-ano', '-p', 'tcp'])
    if not any('Proto' in line and line.rstrip().endswith('PID') for line in tcp.splitlines()):
        raise RuntimeError('netstat inventory is incomplete or unrecognized')
    endpoints = []
    for line in tcp.splitlines():
        parts = line.split()
        if not parts or parts[0] != 'TCP':
            continue
        if len(parts) != 5 or not parts[4].isdigit():
            raise RuntimeError('netstat TCP row is unrecognized')
        try:
            local_port = int(parts[1].rsplit(':', 1)[1])
            remote_port = int(parts[2].rsplit(':', 1)[1])
        except (IndexError, ValueError):
            raise RuntimeError('netstat endpoint is unrecognized') from None
        if port in (local_port, remote_port):
            endpoints.append({'local': parts[1], 'remote': parts[2],
                              'state': parts[3], 'pid': int(parts[4])})
    tasks = run('tasklist', ['/FO', 'CSV', '/NH'])
    processes = []
    for row in csv.reader(io.StringIO(tasks)):
        if not row:
            continue
        if len(row) != 5 or not row[1].isdigit():
            raise RuntimeError('tasklist inventory is incomplete or unrecognized')
        processes.append({'name': row[0], 'pid': int(row[1])})
    if not any(p['pid'] == 4 for p in processes):
        raise RuntimeError('tasklist lacks the System process; inventory is inconclusive')
    return {'tcp_endpoints': endpoints, 'processes': processes}


def check_identity(marker, client):
    """Validate recorded local server identity; legacy markers have only a client PID."""
    identities = [marker]
    if 'server' in marker:
        if not isinstance(marker['server'], dict):
            raise RuntimeError('Unrecognized recorded server identity')
        identities.append(marker['server'])
    for identity in identities:
        for key in ('base_url', 'server_url'):
            if key in identity:
                url = urlsplit(identity[key])
                if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1')
                        or (url.port or 11434) != client.port):
                    raise RuntimeError('Recorded server endpoint differs from recovery endpoint')
        if 'port' in identity and identity['port'] != client.port:
            raise RuntimeError('Recorded server port differs from recovery endpoint')
        if 'host' in identity and identity['host'] not in ('127.0.0.1', 'localhost', '::1'):
            raise RuntimeError('Recorded server host is not local')
    pids = [marker['pid']]
    pids.extend(marker[key] for key in ('server_pid', 'runner_pid') if key in marker)
    if 'server' in marker and 'pid' in marker['server']:
        pids.append(marker['server']['pid'])
    return pids


def owner_alive(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise RuntimeError('Invalid marker PID; manual investigation required')
    if os.name == 'nt':
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: no such PID
                return False
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value == 259  # STILL_ACTIVE; PID reuse conservatively blocks
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def recover(client):
    # Serialize recovery attempts so a second invocation cannot clear a new
    # generation's marker after the first invocation releases quarantine.
    lock = client.pending_file.with_suffix('.recovery-lock')
    try:
        with lock.open('x', encoding='utf-8') as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise RuntimeError('Recovery already running or its lock needs investigation') from None
    try:
        return recover_locked(client)
    finally:
        lock.unlink()


def recover_locked(client):
    verification_start = time.perf_counter()
    path = client.pending_file
    original = path.read_bytes()
    marker = json.loads(original)
    if not isinstance(marker, dict):
        raise ValueError('Marker must contain a JSON object')
    pids = check_identity(marker, client)
    diagnostics = {'recorded_identity': marker, 'pid_checks': [], 'socket_checks': []}
    for pid in pids:
        alive = owner_alive(pid)
        diagnostics['pid_checks'].append({'pid': pid, 'alive': alive})
        if alive:
            raise RuntimeError(f'Recorded client/server PID {pid} is still active; quarantine retained')
    # The quarantine is shared by IPv4/IPv6 aliases, so check both listeners.
    for host in ('127.0.0.1', '::1'):
        try:
            connection = socket.create_connection((host, client.port), timeout=2)
        except ConnectionRefusedError:
            diagnostics['socket_checks'].append({'host': host, 'result': 'refused'})
        except (TimeoutError, OSError) as exc:
            diagnostics['socket_checks'].append({'host': host, 'result': f'{type(exc).__name__}: {exc}'})
            if not WINDOWS:
                raise RuntimeError('Socket check inconclusive; quarantine retained') from None
        else:
            connection.close()
            raise RuntimeError('Ollama port is open; quit the server first; quarantine retained')
    if WINDOWS:
        # Repeat the independent inventories before clearing; an empty filtered
        # findstr result or an absent client PID alone is never sufficient.
        diagnostics['os_checks'] = []
        for _ in range(2):
            inventory = windows_inventory(client.port)
            diagnostics['os_checks'].append(inventory)
            if inventory['tcp_endpoints']:
                raise RuntimeError('OS reports TCP activity on the Ollama port; quarantine retained')
            active = [p for p in inventory['processes']
                      if 'ollama' in p['name'].lower() or 'llama' in p['name'].lower()]
            if active:
                raise RuntimeError('OS reports Ollama/server/runner processes; quarantine retained')
            if any(p['pid'] in pids for p in inventory['processes']):
                raise RuntimeError('OS PID checks contradict each other; quarantine retained')
        # Recheck recorded PIDs to guard restarts / PID reuse during inspection.
        if any(owner_alive(pid) for pid in pids):
            raise RuntimeError('Recorded PID became active during recovery; quarantine retained')
    # Keep the marker exclusive until the diagnostic record has been written.
    if path.read_bytes() != original:
        raise RuntimeError('Marker changed during recovery; quarantine retained')
    diagnostics['shutdown_confirmed_at_unix'] = time.time()
    diagnostics['shutdown_verification_ms'] = (time.perf_counter() - verification_start) * 1000
    diagnostics['actual_server_stop_time'] = 'unknown; observed shutdown confirmation only'
    target = archive_pending(path, recovery='local shutdown established', diagnostics=diagnostics)
    path.unlink()
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:11434')
    parser.add_argument('--case-result', type=Path,
                        help='Existing item checkpoint to associate with shutdown confirmation')
    args = parser.parse_args()
    try:
        case = None
        if args.case_result:
            case = json.loads(args.case_result.read_text(encoding='utf-8'))['result']
            saved_at = args.case_result.stat().st_mtime
        archive = recover(OllamaLocal(base_url=args.base_url))
        print('Recovered; diagnostics:', archive)
        if case is not None:
            record = json.loads(archive.read_text(encoding='utf-8'))
            timing = record['diagnostics']
            report = {'case_result': str(args.case_result), 'recovery_archive': str(archive),
                      'response_return_ms': case.get('actual_return_ms'),
                      'client_worker_cleanup_ms': case.get('cleanup_ms'),
                      'shutdown_confirmed_at_unix': timing['shutdown_confirmed_at_unix'],
                      'shutdown_verification_ms': timing['shutdown_verification_ms'],
                      'saved_response_to_shutdown_confirmation_ms':
                          max(0, (timing['shutdown_confirmed_at_unix'] - saved_at) * 1000),
                      'actual_server_cleanup_duration_ms': None,
                      'note': 'Confirmation lag includes manual intervention/idle time; not server execution time. '
                              'Server resource use remains unknown until shutdown is confirmed.'}
            report_path = args.case_result.parent.parent / ('cleanup-' + archive.stem + '.json')
            with report_path.open('x', encoding='utf-8') as f:
                json.dump(report, f, indent=2)
            print('Separate response/cleanup timing:', report_path)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Quarantine retained: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
