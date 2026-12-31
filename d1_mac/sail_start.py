"""Split the same public packed page; include only digests for OEM assets."""
import gzip,hashlib,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from .arc_local import pack
from .fetch_meshes import MESHES
from d1_gpu_lab import assets


def build(root,policy='sail'):
    folder=root/'sail-parts'
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'site.html'
        pack(root,path,public=True,policy=policy)
        stream=gzip.compress(path.read_bytes(),6,mtime=0)
    parts=[]
    block=192*1024
    for start in range(0,len(stream),block):
        buf=stream[start:start+block]
        parts.append(hashlib.sha256(buf).hexdigest())
        (folder/(parts[-1]+'.bin')).write_bytes(buf)
    hashes={k:digest for k,(_,digest) in MESHES.items()}
    hashes['robot.xml']=assets.ROBOT_SHA
    template=Path(__file__).with_suffix('.html').read_text()
    if policy=='reef':
        template=template.replace('Sail','Reef').replace('SAIL','REEF').replace('双侧错位越障试验道','联合绕行越障试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','相机观测双侧净空，策略联合选择方向、幅度、回切点和纵速。')
    if policy=='tack':
        template=template.replace('Sail','Tack').replace('SAIL','TACK').replace('双侧错位越障试验道','反馈制动越障试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','D435 在绕行中再次测量侧墙与挡块，策略据此选择制动速度和回切点。')
    if policy=='pulse':
        template=template.replace('Sail','Pulse').replace('SAIL','PULSE').replace('双侧错位越障试验道','高速轮腿试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','指令 2.10 m/s，连续四道横障与单侧起伏。轮腿策略以 50 Hz 调整姿态和支撑。')
    if policy=='forge':
        template=template.replace('Sail','Forge').replace('SAIL','FORGE').replace('双侧错位越障试验道','落地与连续越障').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','原厂 D1 · 每 20 毫秒更新一次控制。回看起跳距离修正、前后轮腿指令与主动制动。')
    if policy=='echo':
        template=template.replace('Sail','Echo').replace('SAIL','ECHO').replace('双侧错位越障试验道','双障联动实验').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','原厂 D1 · 每 20 毫秒更新一次控制。在回看中查看跨障记忆策略对起跳距离的修正。')
    if policy=='nova':
        template=template.replace('Sail','Nova').replace('SAIL','NOVA').replace('双侧错位越障试验道','跨障记忆与轮腿控制').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','原厂 D1 · 每 20 毫秒更新一次控制。逐拍回看起跳请求、前后轴动作与恢复。')
    if policy=='apex':
        template=template.replace('Sail','Apex').replace('SAIL','APEX').replace('双侧错位越障试验道','起跳与后足净空试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','原厂 D1 · 从深度与轮腿反馈选择蹬伸时机。结束后可逐拍回看前后轴动作。')
    if policy=='kite':
        template=template.replace('Sail','Kite').replace('SAIL','KITE').replace('双侧错位越障试验道','连续轮腿控制试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','原厂 D1 · 每 20 毫秒生成前后轮腿目标。试跑结束后可逐拍回看动作。')
    if policy=='vista':
        template=template.replace('Sail','Vista').replace('SAIL','VISTA').replace('双侧错位越障试验道','横向感知与主动制动').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','用原厂 D1 试跑移动横障。回看时选择空间感知，查看障碍宽度、左右轮覆盖与预计刹停余量。')
    if policy=='cedar':
        template=template.replace('Sail','Cedar').replace('SAIL','CEDAR').replace('双侧错位越障试验道','逐拍控制轮腿与制动').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','选择三连跳或制动试验道。每 20 ms 查看一次轮腿控制，比较网络请求与限幅后的目标，拖动曲线可回看。')
    if policy=='pivot':
        template=template.replace('Sail','Pivot').replace('SAIL','PIVOT').replace('双侧错位越障试验道','什么时候需要调整轮腿动作？').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','试跑移动横障三连跳，查看 D1 如何在保持与干预之间选择，再根据下一障的观测修正动作。可切换到两种制动试验。')
    if policy=='lever':
        template=template.replace('Sail','Lever').replace('SAIL','LEVER').replace('双侧错位越障试验道','比较轮腿动作对下一跳的影响').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','试跑三连跳，查看同一时刻不同动作对后足净空、落地和下一跳的影响。也可切换到制动试验道。')
    if policy=='span':
        template=template.replace('Sail','Span').replace('SAIL','SPAN').replace('双侧错位越障试验道','移动横障与连续决策').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','D1 根据模拟传感器读数，在腾空与落地恢复时调整下一段动作。试跑三连跳，或切换到主动制动试验道。')
    if policy=='prism':
        template=template.replace('Sail','Prism').replace('SAIL','PRISM').replace('双侧错位越障试验道','移动横障与动作选择').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','D1 根据模拟传感器读数比较多种轮腿动作，预测净空与落地风险。试跑三连跳，或切换到主动制动试验道。')
    if policy=='vault':
        template=template.replace('Sail','Vault').replace('SAIL','VAULT').replace('双侧错位越障试验道','移动横障与后轴净空').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','D1 依靠模拟 IMU、编码器和深度图调整轮腿。试跑三连跳，或切换到主动制动试验道。')
    if policy=='keel':
        template=template.replace('Sail','Keel').replace('SAIL','KEEL').replace('双侧错位越障试验道','移动横障与主动制动').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','D1 从模拟 IMU、编码器和深度图估计姿态。试跑三连跳，或切换到主动制动试验道。')
    if policy=='axis':
        template=template.replace('Sail','Axis').replace('SAIL','AXIS').replace('双侧错位越障试验道','前后轮腿独立控制').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','在三道移动横障前，D1 根据模拟 IMU、关节编码器和 D435 深度数据估计运动，控制前后轮腿。')
    if policy=='flux':
        template=template.replace('Sail','Flux').replace('SAIL','FLUX').replace('双侧错位越障试验道','连续移动横障试验道').replace('右绕、踏越、跳跃和左绕由相机与机载传感器自主决策。','三道横障往复移动。D435 连续测距，轮腿策略根据观测调整收腿、伸展与恢复。')
    (root/(policy+'-start.html' if policy in ('reef','tack','pulse','flux','axis','keel','vault','prism','span','lever','pivot','cedar','vista','kite','apex','nova','echo','forge') else 'start.html')).write_text(template.replace('__INDEX__',json.dumps(dict(parts=parts,assets=hashes))))


if __name__=='__main__':
    build(Path(sys.argv[1]))
