import { AlertCircle, FileText, Play, Upload } from 'lucide-react'
import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { continueRun, createRun, uploadFiles } from '../api'

export default function RunCreatePage() {
  const navigate = useNavigate()
  const fileRef = useRef<HTMLInputElement>(null)
  const [goal, setGoal] = useState('')
  const [audience, setAudience] = useState('课程实验报告')
  const [files, setFiles] = useState<File[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const chooseFiles = (event: ChangeEvent<HTMLInputElement>) => setFiles(Array.from(event.target.files ?? []))
  const dropFiles = (event: DragEvent) => { event.preventDefault(); setFiles(Array.from(event.dataTransfer.files)) }

  const submit = async () => {
    if (!goal.trim()) return setError('请输入分析目标')
    setBusy(true); setError('')
    try {
      const detail = await createRun({ goal: goal.trim(), audience })
      if (files.length) await uploadFiles(detail.run.run_id, files)
      await continueRun(detail.run.run_id)
      navigate(`/runs/${detail.run.run_id}`)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '创建 Run 失败')
    } finally { setBusy(false) }
  }

  return <div>
    <div className="page-header"><h2>创建 EEG 分析 Run</h2><p>上传材料后，模型将显式激活项目 Skill 并选择受控工具。</p></div>
    <div className="grid-2">
      <div className="card">
        <div className="card-title"><FileText size={18} />Run 信息</div>
        <div className="form-group"><label>分析目标</label><textarea className="form-textarea" rows={5}
          value={goal} onChange={event => setGoal(event.target.value)}
          placeholder="例如：检查该 BrainVision 数据集，或预处理连续静息态 EEG 并生成 QC 产物" /></div>
        <div className="form-group"><label>报告受众</label><select className="form-select" value={audience}
          onChange={event => setAudience(event.target.value)}><option>课程实验报告</option><option>研究笔记</option><option>学术论文</option></select></div>
        <div className="form-group"><label>实验材料</label><div className="upload-area" onDrop={dropFiles}
          onDragOver={event => event.preventDefault()} onClick={() => fileRef.current?.click()}>
          <Upload size={30} /><p>点击或拖入 SET/FDT、VHDR/VMRK/EEG、统计表或文本</p>
          {files.length > 0 && <p className="accent-text">{files.map(file => file.name).join('、')}</p>}
        </div><input hidden multiple ref={fileRef} type="file" onChange={chooseFiles}
          accept=".set,.fdt,.vhdr,.vmrk,.eeg,.csv,.tsv,.xlsx,.json,.md,.txt,.png,.jpg,.jpeg" /></div>
        {error && <p className="error-text"><AlertCircle size={15} />{error}</p>}
        <button className="btn btn-primary" disabled={busy || !goal.trim()} onClick={submit}>
          <Play size={16} />{busy ? '创建并启动中…' : '创建并启动'}</button>
      </div>
      <div className="card"><div className="card-title">首阶段边界</div><ul className="feature-list">
        <li>MATLAB/EEGLAB 可做只读检查；连续预处理须先检查且每次执行都单独授权，原始上传不会被修改。</li>
        <li>统计表会标准化为可审计 JSON，缺失字段不会补造。</li>
        <li>报告为 Markdown；RAG、视觉分析、PDF 与微调明确延后。</li>
        <li>所有 Skill 位于本项目，不读取或修改全局 Skill。</li>
      </ul></div>
    </div>
  </div>
}
