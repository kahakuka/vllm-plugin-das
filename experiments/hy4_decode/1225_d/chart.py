"""Render the completed 16-card trials from results.csv to a standalone report."""
import csv
import html
from pathlib import Path

rows = [r for r in csv.DictReader(Path('results.csv').open())
        if r['verified'] == 'True' and r['cards'] == '16' and r['failed'] == '0']
rows.sort(key=lambda r: int(r['tier'].split('x')[1]))
parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HY4-Channel · Decode 性能</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;color:#16344b;max-width:1060px;margin:3% auto;padding:0 3%}
h1{font-size:26px;margin-bottom:4px}p{margin:6px 0 16px}svg{width:100%}
text{fill:#40576d;font-size:15px}circle{fill:#839eb2;opacity:.55}
.long{fill:#0059ad;opacity:.9;stroke:white}circle:hover{fill:#dc5518;opacity:1;stroke:#7d350b}
body:has(#only:checked) .short{display:none}label{margin-right:2em}strong{color:#0059ad}
</style>
<h1>HY4-Channel · 单卡输出吞吐与平均 TPOT</h1>
<p>16 卡独立 D 服务　输入 122112　输出 1078　DFly 合成接受长度 4　模拟 KV</p>
<label><input type="checkbox" id="only"> 只看长测</label>
<strong>● 长测（请求数 ≥ 并发数 × 10）</strong>　<span style="color:#678399">● 短测</span>
<svg viewBox="0 0 1040 535" role="img" aria-label="吞吐和平均 TPOT 散点图，左上绿色区域为目标">
<rect x="80" y="30" width="125" height="135" fill="#d6f7e4"/>
<text x="104" y="68">达标区</text>''']
for t in range(20, 56, 5):
    x = 80 + 25*(t-20)
    parts.append(f'<path d="M{x},30V480" stroke="#dce4eb"/><text x="{x}" y="503" text-anchor="middle">{t}</text>')
for v in range(0, 25001, 3000):
    y = 480 - v*0.0175
    parts.append(f'<path d="M80,{y}H955" stroke="#dce4eb"/><text x="69" y="{y+5}" text-anchor="end">{v:,}</text>')
parts.append('''<path d="M205,30V480 M80,165H955" stroke="#118653" stroke-dasharray="6 4"/>
<text x="12" y="20">单卡 TPM</text><text x="433" y="530">客户端平均 TPOT（ms）</text>''')
for row in rows:
    ms, tpm = float(row['mean_tpot_ms']), float(row['tpm'])
    long = int(row['tier'].split('x')[1]) >= 10
    title = html.escape(f"{row['label']} · {row['tier']} · {row['completed']} 请求 | "
                        f"{ms:.5f} ms · {tpm:,.1f} TPM · {float(row['rps']):.5f} RPS | 服务端 {float(row['server_tpot_ms']):.3f} ms")
    parts.append(f'<circle class="{"long" if long else "short"}" cx="{80+(ms-20)*25:.2f}" '
                 f'cy="{480-tpm*0.0175:.2f}" r="{6 if long else 4}"><title>{title}</title></circle>')
parts.append(f'''</svg><p>共 {len(rows)} 档。悬停查看组名和指标。目标为同一轮低于 25 ms 且超过 18,000 TPM。
吞吐按整轮完成时间计算。排除诊断、失败及未通过校验的记录。<a href="results.csv">查看完整数据</a></p></html>''')
Path('performance.html').write_text('\n'.join(parts), encoding='utf-8')
