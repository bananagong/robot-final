import { spawn } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import net from 'node:net';
import { createInterface } from 'node:readline/promises';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { openBrowser } from './open-browser.mjs';

const website = new URL('../', import.meta.url);
const settings = new URL('.pj7-cloud-target', website);
const loopback = '127.0.0.1';
const children = new Set();
let stopping = false;

function stop(code) {
  stopping = true;
  for (const child of children) child.kill();
  process.exit(code);
}

function launch(program, args, options = {}) {
  const child = spawn(program, args, {stdio: 'inherit', ...options});
  children.add(child);
  child.on('error', error => { console.error(error.message); stop(1); });
  child.on('exit', code => {
    children.delete(child);
    if (!stopping) {
      console.error(`${program} 已退出。请核对云主机状态，重新双击启动器后输入当前公网 IP。`);
      stop(code || 1);
    }
  });
  return child;
}

async function availablePort(port) {
  const probe = net.createServer();
  return new Promise((resolve, reject) => {
    probe.once('error', reject);
    probe.listen(port, loopback, () => {
      const chosen = probe.address().port;
      probe.close(() => resolve(chosen));
    });
  });
}

async function main() {
  let target = '';
  try { target = (await readFile(settings, 'utf8')).trim(); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
  const user = target.includes('@') ? target.split('@')[0] : 'ubuntu';
  const hint = target ? `直接回车沿用 ${target}` : `默认用户 ${user}`;
  const input = createInterface({input: process.stdin, output: process.stdout});
  try {
    let suppliedTarget = process.env.PJ7_SSH_TARGET;
    for (;;) {
      const answer = (suppliedTarget || await input.question(`粘贴本次开机的公网 IP（${hint}）：`)).trim();
      suppliedTarget = undefined;
      const candidate = answer ? (answer.includes('@') ? answer : `${user}@${answer}`) : target;
      const match = /^([a-zA-Z0-9_][\w.-]*)@([a-zA-Z0-9][\w.-]*)$/.exec(candidate);
      if (match && (!/^[\d.]+$/.test(match[2]) || net.isIPv4(match[2]))) {
        target = candidate;
        break;
      }
      console.log('请输入有效的公网 IPv4 地址、域名或 用户名@主机。');
    }
  } finally { input.close(); }
  const tunnels = new Map();
  const forwarding = [];
  for (const remotePort of [8018, 18018]) {
    let localPort = await availablePort(0);
    while ([...tunnels.values()].includes(localPort)) localPort = await availablePort(0);
    tunnels.set(remotePort, localPort);
    forwarding.push('-L', `${loopback}:${localPort}:${loopback}:${remotePort}`);
  }
  const script = (await readFile(new URL('../../pj7/start-cloud.sh', import.meta.url), 'utf8')).replaceAll('\r\n', '\n');
  const payload = Buffer.from(script).toString('base64');
  // Install atomically, including when two clients connect at the same time.
  const remote = `set -eu; cd ~; mkdir -p pj7-web; tmp=$(mktemp pj7-web/start-workbench.XXXXXX); echo '${payload}' | base64 -d > "$tmp"; chmod 700 "$tmp"; mv "$tmp" pj7-web/start-workbench; ./pj7-web/start-workbench; exec cat >/dev/null`;
  console.log(`正在连接 ${target}。如有提示，请在此窗口输入 SSH 密码。三项服务就绪后将打开网页。`);
  const ssh = launch(process.platform === 'win32' ? 'ssh.exe' : 'ssh', ['-T', '-o', 'ConnectTimeout=15',
    '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
    ...(process.env.PJ7_SSH_IDENTITY ? ['-i', process.env.PJ7_SSH_IDENTITY] : []),
    ...forwarding, target, remote], {stdio: ['inherit', 'pipe', 'inherit']});
  const messages = createInterface({input: ssh.stdout});
  let localPort;
  for await (const line of messages) {
    const match = /^PJ7_WORKBENCH_READY=(\d+)$/.exec(line);
    if (match && tunnels.has(Number(match[1]))) {
      localPort = tunnels.get(Number(match[1]));
      break;
    }
    console.log(line);
  }
  if (!localPort) throw Error('SSH 连接在云端就绪前关闭。');
  const backend = `http://${loopback}:${localPort}`;
  await writeFile(settings, target + '\n');
  const webPort = await availablePort(4181).catch(error => {
    if (error.code !== 'EADDRINUSE') throw error;
    return availablePort(0);
  });
  const page = `http://${loopback}:${webPort}`;
  launch(process.execPath, ['--watch-path=server.mjs', 'server.mjs'], {cwd: fileURLToPath(website), env: {...process.env, HOST: loopback,
    PORT: String(webPort), ROBOT_BACKEND_URL: backend, ROBOTWIN_BACKEND_URL: backend}});
  for (let i = 0; i < 30; i++) {
    const config = await fetch(page + '/api/config', {signal: AbortSignal.timeout(6000)}).then(r => r.json()).catch(() => null);
    if (config?.supportsPlaceRuns && config?.modelStatus?.ready && config.modelStatus.pusht?.ready && config.modelStatus.robotwin?.ready) {
      console.log(`工作台已就绪：${page} 。请保持此窗口开启，按 Ctrl+C 断开连接。`);
      openBrowser(page);
      return;
    }
    await delay(500);
  }
  throw Error('本机网页未能连通三个模型服务。');
}
process.on('SIGINT', () => stop(0));
process.on('SIGTERM', () => stop(0));
main().catch(error => { console.error(error.message); stop(1); });
