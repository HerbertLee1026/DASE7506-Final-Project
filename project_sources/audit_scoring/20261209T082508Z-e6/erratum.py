"""Render the same correction in a standalone erratum, the report, and its template."""
from paths import *
import difflib

def paragraph():
    rr=csvs(D/'seed_counts.csv');total=rr[-1]
    n=int(total['raw_rows']);cap=int(total['hit_96']);p=int(total['strict_parsed']);both=int(total['hit_and_parsed'])
    return (f'E6 正式训练的三个种子各贡献 1,000 条唯一轨迹。按新增 token 计数，达到 96 的有 {cap:,}/{n:,}（{100*cap/n:.1f}%），其中 {total["eos_at_96"]} 条的第 96 个 token 是 EOS。'
            f'按生成配置与 token 序列可唯一归因为长度限制的有 {int(total["length_only"]):,} 条。训练日志未保存逐条停止原因。'
            f'按历史严格末行规则解析出数值的有 {p}/{n:,}（{100*p/n:.2f}%），其中 {both} 条达到 96。'
            '触顶率衡量生成长度，解析率衡量指定格式的可提取性。这两项计数都不足以判定每道题是否完成推理。')
def main():
    note=paragraph()
    old=(D/'original/phase2_report.md').read_text()
    key='对训练后保存的轨迹离线解码，严格解析成功率为'
    lines=old.splitlines();ix=next(i for i,l in enumerate(lines) if l.startswith(key));lines.insert(ix,note+'\n')
    new='\n'.join(lines)+'\n'
    # Retain the original report's links when reading the copy from inside the audit directory.
    import re
    new=re.sub(r'(\]\()(?!(?:https?:|/|#))',r'\1../../phase2/',new)
    (D/'phase2_report_corrected.md').write_text(new)
    src=(D/'original/report.py').read_text()
    mark='        "",f"对训练后保存的轨迹离线解码'
    assert src.count(mark)==1
    import inspect,ast
    helper=inspect.getsource(paragraph).replace("rr=csvs(D/'seed_counts.csv');total=rr[-1]", "with (Path(__file__).resolve().parents[1]/'seed_counts.csv').open(newline='') as stream:\n        total=list(csv.DictReader(stream))[-1]")
    after=src.replace('def fmt(v,n=2):',helper+'\n'+'def fmt(v,n=2):').replace(mark,'        "",paragraph(),\n'+mark)
    after=after.replace('(PH/"phase2_report.md").write_text','(Path(__file__).resolve().parents[1]/"phase2_report_from_template.md").write_text')
    (D/'fixed/report.py').write_text(after)
    ns={'__file__':str(D/'fixed/report.py'),'Path':Path,'csv':csv}
    exec(compile(helper,'phase2.audit.template','exec'),ns)
    assert ns['paragraph']()==note
    ast.parse(after)
    patches=[]
    for name,old,new in [('phase2_report.md',old,new),('report.py',src,after)]:
        patches.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'original/'+name,'corrected/'+name))
    (D/'phase2_report.patch').write_text(''.join(patches))
    (D/'phase2_erratum.md').write_text('# Phase 2 训练轨迹计数勘误与补注\n\n'+note+'\n\n原文使用“触及”和“严格解析成功”，两个百分比均可复现。原文将长度效果列为待检验假设。本次补入分子、分母及 EOS 同位情况，没有发现原报告声称 94.3% 都没有算完。修订稿保留历史官方测试段落，未重评其预测。\n')
if __name__=='__main__':main()

