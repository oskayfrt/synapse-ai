import React, {useEffect, useRef, useState} from 'react';
import {ArrowUp, Check, Download, LoaderCircle, Maximize2, RefreshCw, Search, Trash2, X} from 'lucide-react';
import ResearchArchive, {type Dashboard, type Model, type Result} from './ResearchArchive';
import {deleteAnalysis, loadAnalyses, saveAnalysis, type SavedAnalysis} from './history';

type Page = 'analysis' | 'history' | 'comparison' | 'dataset';
type Modal = 'upload' | 'report' | 'about' | 'menu' | 'saved' | 'image' | null;
type ImageInfo = {file: File; width: number; height: number};
const asset = (name: string) => `/design/${name}`;
const modelNames = ['resnet18', 'densenet121'];
const classes = ['glioma', 'meningioma', 'pituitary', 'notumor'];
const labels: Record<string, string> = {glioma: 'Glioma', meningioma: 'Meningioma', pituitary: 'Hipofiz tümörü', notumor: 'Tümör yok'};
const classColors = ['#4662d9', '#7a73d4', '#4b9db2', '#76aa9d'];
const examples = ['3a1cf484694945b6.png', '514ca018137e9f02.png', 'c0b015e74e8f85c3.png', '235784757e874cfa.png'];
const navigation: {id: Page; label: string; icon: string; activeIcon: string}[] = [
  {id: 'analysis', label: 'Görüntü Analizi', icon: '354f12b73b311a66.svg', activeIcon: 'b4e5eb2baf5e9207.svg'},
  {id: 'history', label: 'Analiz Geçmişi', icon: '3919453643f136ba.svg', activeIcon: '4c9974011e116f3c.svg'},
  {id: 'comparison', label: 'Model Karşılaştırması', icon: 'aa667d8e4af6f526.svg', activeIcon: '5ac4557ed21d626f.svg'},
  {id: 'dataset', label: 'Veri Seti', icon: 'd1a8c115b0ca86a4.svg', activeIcon: 'cc40662547230e8f.svg'},
];
const headings = {
  analysis: ['Görüntü analizi', 'MR görüntüsü yükleyerek model sonuçlarını karşılaştırın.'],
  history: ['Analiz geçmişi', 'Kaydedilen görüntüleri ve model tahminlerini inceleyin.'],
  comparison: ['Model karşılaştırması', 'İki mimarinin aynı veri bölümü üzerindeki performansı.'],
  dataset: ['Veri seti', 'Dört sınıf, ortak veri ayrımı ve örnek MR görüntüleri.'],
};
const modelName = (name: string) => name === 'resnet18' ? 'ResNet18' : name === 'densenet121' ? 'DenseNet121' : name;
const pct = (value?: number, digits = 0) => typeof value === 'number' && Number.isFinite(value) ? `%${(value * 100).toLocaleString('tr-TR', {maximumFractionDigits: digits})}` : '—';
const num = (value?: number) => value === undefined ? '—' : value.toLocaleString('tr-TR');
const size = (file: File) => file.size < 1024 * 1024 ? `${Math.round(file.size / 1024)} KB` : `${(file.size / 1024 / 1024).toLocaleString('tr-TR', {maximumFractionDigits: 1})} MB`;
function leadingClass(model?: Model) {
  const scores = model?.probabilities;
  if (!model?.available || !scores) return undefined;
  return Object.keys(scores).filter(key => classes.includes(key) && Number.isFinite(scores[key]))
    .sort((a,b) => scores[b] - scores[a])[0];
}
function verdict(model?: Model) {
  if(model?.uncertain)return 'Belirsiz sınıflandırma';
  const key = leadingClass(model);
  return key ? labels[key] + ' · ' + pct(model?.probabilities?.[key], 1) : 'Sonuç yok';
}
const dateText = (date: string) => new Date(date).toLocaleString('tr-TR', {dateStyle: 'medium', timeStyle: 'short', timeZone: 'Europe/Istanbul'});

function usePreview(file?: File) {
  const [url, setUrl] = useState('');
  useEffect(() => {
    if (!file) {setUrl(''); return;}
    const next = URL.createObjectURL(file); setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);
  return url;
}
function Thumbnail({file}: {file: File}) {
  const url = usePreview(file);
  return <img className="history-thumbnail" src={url || undefined} alt="Kaydedilen MR görüntüsü"/>;
}
function analysisBody(image:ImageInfo){
  const body=new FormData();
  body.append('file', image.file);
  return body;
}

function ResultCard({model}: {model: Model}) {
  const top = leadingClass(model);
  return <article className="result-panel">
    <div className="result-heading"><h3>{modelName(model.name)}</h3><span>{top ? `${((model.milliseconds ?? 0) / 1000).toFixed(2)} sn` : 'Sonuç üretilemedi'}</span></div>
    {top ? <><span className="score-caption">{model.uncertain ? "Skor farkı düşük" : "En yüksek model skoru"}</span><h4>{verdict(model)}</h4><p>{model.uncertain ? "İlk iki skor arasındaki fark, referans grubunun en düşük %5’lik aralığında. Tek bir sınıf öne çıkarılmadı." : "Bu skor, kişide tümör bulunma olasılığını göstermez."}</p><span className="probability-label">Sınıf skorları</span>
      <div className="probabilities">{classes.map(key => <div className={'probability ' + (!model.uncertain && top === key ? 'predicted' : '')} key={key}><div><span>{labels[key]}</span><span>{pct(model.probabilities?.[key], 1)}</span></div><div className="bar-track"><span style={{width: `${(model.probabilities?.[key] ?? 0) * 100}%`}}/></div></div>)}</div>
    </> : <div className="model-error"><p>{model.message ?? 'Model yüklenemedi. Bağlantıyı kontrol edip yeniden deneyin.'}</p></div>}
  </article>;
}
function Comparison({data}: {data: Dashboard | null}) {
  const [scope, setScope] = useState<'test' | 'validation'>('test');
  const [showArchive, setShowArchive] = useState(false);
  const runs = modelNames.map(name => {
    const matches = data?.runs.filter(run => run.config.name === name && (scope === 'validation' ? run.evaluation_scope === 'validation_only' : run.evaluation_scope !== 'validation_only')) ?? [];
    const active = data?.models.find(model => model.name === name)?.version?.replace(/^colab-/, '');
    return matches.find(run => `${run.config.name}-${run.config.variant}-${run.config.seed}` === active) ?? matches.find(run => run.config.variant === 'baseline' && run.config.seed === 42) ?? matches[0];
  });
  const metrics = runs.map(run => run?.evaluations?.find(e => e.target === .95)?.metrics);
  const rows = [
    {label: 'Doğruluk', values: metrics.map(m => pct(m?.accuracy, 2))},
    {label: 'Makro-F1', values: metrics.map(m => m?.macro_f1?.toLocaleString('tr-TR', {minimumFractionDigits: 3, maximumFractionDigits: 3}) ?? '—')},
    {label: 'Duyarlılık', values: metrics.map(m => pct(m?.sensitivity, 2))},
    {label: 'Yanlış pozitif oranı', values: metrics.map(m => pct(m?.fpr, 2))},
  ];
  return <div className="comparison-page">
    <div className="comparison-toolbar"><div className="tabs scope-tabs" role="tablist" aria-label="Veri bölümü">{(['validation', 'test'] as const).map(value => <button key={value} role="tab" aria-selected={scope === value} className={scope === value ? 'active' : ''} onClick={() => setScope(value)}>{value === 'test' ? 'Test' : 'Doğrulama'}</button>)}</div><span className="info-badge">Yerel deney kayıtları · Gerçek ölçümler</span></div>
    <section className="card performance-card"><h2>Model performansı</h2><p className="muted">{scope === 'test' ? 'Test' : 'Doğrulama'} veri bölümü · %95 doğrulama duyarlılığı hedefi</p><div className="table-scroll"><table className="comparison-table"><thead><tr><th>Metrik</th><th>ResNet18</th><th>DenseNet121</th></tr></thead><tbody>{rows.map(row => <tr key={row.label}><th scope="row">{row.label}</th>{row.values.map((value, i) => <td key={i}>{value}</td>)}</tr>)}</tbody></table></div><div className="comparison-runs">{runs.map((run, i) => <span key={i}>{modelName(modelNames[i])}: {run ? `${run.config.variant} · seed ${run.config.seed}` : 'Bu kapsamda tamamlanmış değerlendirme yok'}</span>)}</div></section>
    <section className="reading-note"><h3>Nasıl okunmalı?</h3><p>Doğruluk, makro-F1 ve duyarlılık için yüksek; yanlış pozitif oranı için düşük değer daha iyidir.</p><p className="muted">Değerler yerel görüntü grubu bölmesine aittir. Hasta düzeyinde veya klinik performans doğrulaması değildir. Eksik ölçümler “—” ile gösterilir.</p></section>
    <section className="evaluation-note"><strong>Ortak değerlendirme</strong><p>Aynı ön işleme · Aynı sınıflar · Aynı sabit veri bölümü</p></section>
    <details className="research-details" onToggle={event => setShowArchive(event.currentTarget.open)}><summary>Eğitim kayıtları, grafikler ve deney ayrıntıları</summary>{showArchive && <ResearchArchive data={data}/>}</details>
  </div>;
}
function Dataset({data}: {data: Dashboard | null}) {
  const audit = data?.audit, split = Object.entries(data?.split ?? {}), total = split.reduce((sum, [, value]) => sum + value, 0);
  const splitLabels: Record<string, string> = {train: 'Eğitim', selection: 'Model seçimi', calibration: 'Kalibrasyon', threshold: 'Eşik belirleme', test: 'Test', val: 'Doğrulama', validation: 'Doğrulama'};
  return <div className="dataset-page"><div className="info-banner">Yerel veri denetimi · Sayılar API’den alınır. Aşağıdaki görüntüler tasarımdan alınmış temsili örneklerdir.</div>
    <div className="example-grid">{classes.map((key, i) => <article className="example-card" key={key}><div><img src={asset(examples[i])} alt={`${labels[key]} için temsili MR görüntüsü`}/></div><h3>{labels[key]}</h3><p>Temsili görüntü</p></article>)}</div>
    <div className="two-column dataset-statistics"><section className="card"><h2>Sınıf dağılımı</h2><p className="muted">Toplam {num(audit?.total)} görüntü · Yerel veri seti</p>{audit ? classes.map((key, i) => <div className="class-row" key={key}><div><span>{labels[key]}</span><span>{num(audit.class_counts[key])} · {pct(audit.class_counts[key] / audit.total, 1)}</span></div><div className="bar-track"><span style={{width: `${audit.class_counts[key] / audit.total * 100}%`, background: classColors[i]}}/></div></div>) : <p className="empty-copy">Veri denetimi henüz oluşturulmadı.</p>}</section>
      <section className="card"><h2>Veri ayrımı</h2><p className="muted">Aynı ayrım her iki model için kullanılır.</p>{split.length ? <><div className="split-bar">{split.map(([key, value], i) => <span key={key} title={`${splitLabels[key] ?? key}: ${num(value)}`} style={{flex: value, background: ['#4662d9', '#7e8fe3', '#9aa8eb', '#b0bcef', '#cad3f5'][i % 5]}}/>)}</div><div className="split-list">{split.map(([key, value]) => <div key={key}><span>{splitLabels[key] ?? key}</span><span>{num(value)} görüntü · {pct(value / total, 1)}</span></div>)}</div></> : <p className="empty-copy">Veri ayrımı henüz oluşturulmadı.</p>}<p className="card-note">Benzer görüntüler aynı grupta tutulur. Hasta düzeyinde ayrım doğrulanamaz.</p></section></div>
    <details className="card quality-details"><summary>Veri kalitesi ve tekrar denetimi</summary><div className="quality-grid">{[{label: 'Bozuk dosya', value: audit?.broken.length}, {label: 'Birebir tekrar fazlası', value: audit?.byte_duplicate_excess}, {label: 'Piksel tekrarı fazlası', value: audit?.pixel_duplicate_excess}, {label: 'Yakın tekrar çifti', value: audit?.near_pairs}, {label: 'Tekrar grubu', value: audit?.duplicate_groups}, {label: 'En büyük grup', value: audit?.largest_group}].map(item => <div key={item.label}><span>{item.label}</span><strong>{num(item.value)}</strong></div>)}</div></details>
  </div>;
}

export default function App() {
  const [page, setPage] = useState<Page>('analysis');
  const [data, setData] = useState<Dashboard | null>(null), [loading, setLoading] = useState(true), [loadError, setLoadError] = useState('');
  const [imageInfo, setImageInfo] = useState<ImageInfo | null>(null);
  const [result, setResult] = useState<Result | null>(null), [view, setView] = useState<'original' | 'heatmap'>('original');
  const [heatModel, setHeatModel] = useState('resnet18'), [opacity, setOpacity] = useState(60);
  const [busy, setBusy] = useState<'analysis' | 'pdf' | 'save' | null>(null), [validating, setValidating] = useState(false), [dragging, setDragging] = useState(false);
  const [error, setError] = useState(''), [uploadError, setUploadError] = useState(''), [modal, setModal] = useState<Modal>(null);
  const [history, setHistory] = useState<SavedAnalysis[]>([]), [historyError, setHistoryError] = useState('');
  const [query, setQuery] = useState(''), [dateFilter, setDateFilter] = useState('all'), [historyPage, setHistoryPage] = useState(1);
  const [analysisId, setAnalysisId] = useState(''), [analysisDate, setAnalysisDate] = useState(''), [saved, setSaved] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null), dialog = useRef<HTMLDivElement>(null), resultHeading = useRef<HTMLHeadingElement>(null), validationToken = useRef(0);
  const preview = usePreview(imageInfo?.file);
  const activeHeatmap = result?.models.find(model => model.name === heatModel && model.available);
  const heatmapReady = !!activeHeatmap?.heatmap && !!activeHeatmap.aligned_original;
  const ready = data?.models.some(model => model.available) ?? false;
  async function refresh() {
    setLoading(true); setLoadError('');
    try {const response = await fetch('/api/dashboard'); if (!response.ok) throw new Error(); setData(await response.json());}
    catch {setLoadError('Sunucuya bağlanılamadı. Yerel sunucunun açık olduğunu kontrol edin.');}
    finally {setLoading(false);}
  }
  useEffect(() => {void refresh(); void loadAnalyses().then(setHistory).catch(() => setHistoryError('Tarayıcı geçmişine erişilemiyor. Analizler bu oturumda kullanılabilir.'));}, []);
  useEffect(() => {document.documentElement.removeAttribute('data-theme');}, []);
  useEffect(() => {setHistoryPage(1);}, [query, dateFilter]);
  useEffect(() => {
    if (!modal) return;
    const previous = document.activeElement as HTMLElement | null, overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden'; dialog.current?.querySelector<HTMLElement>('[data-autofocus]')?.focus();
    function onKey(event: KeyboardEvent) {
      if (event.key === 'Escape') closeModal();
      if (event.key !== 'Tab') return;
      const focusable = Array.from(dialog.current?.querySelectorAll<HTMLElement>('button:not(:disabled), input:not(:disabled), select:not(:disabled), a[href], [tabindex="0"]') ?? []).filter(element => element.getClientRects().length);
      const first = focusable[0], last = focusable.at(-1);
      if (event.shiftKey && document.activeElement === first) {event.preventDefault(); last?.focus();}
      else if (!event.shiftKey && document.activeElement === last) {event.preventDefault(); first?.focus();}
    }
    document.addEventListener('keydown', onKey);
    return () => {document.body.style.overflow = overflow; document.removeEventListener('keydown', onKey); previous?.focus();};
  }, [modal]);
  function closeModal() {validationToken.current++; setValidating(false); setModal(null);}
  function navigate(next: Page) {setPage(next); closeModal(); window.scrollTo({top: 0});}
  function openUpload() {if (busy) return;  setUploadError(''); setModal('upload');}
  async function selectExample() {
    if (busy || validating) return;
    const token = ++validationToken.current;
    setUploadError(''); setValidating(true);
    try {
      const response = await fetch(asset(examples[0]));
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (token !== validationToken.current) return;
      await selectFile(new File([blob], 'temsili-beyin-mr.png', {type: 'image/png'}));
    } catch {if (token === validationToken.current) setUploadError('Örnek görüntü açılamadı. Cihazınızdan bir dosya seçebilirsiniz.');}
    finally {if (token === validationToken.current) setValidating(false);}
  }
  async function selectFile(file?: File) {
    if (!file || busy) return;
    const token = ++validationToken.current; setValidating(false); setUploadError('');  setModal('upload');
    if (!/\.(jpg|jpeg|png)$/i.test(file.name) || !['image/jpeg', 'image/png', ''].includes(file.type)) {setUploadError('Yalnızca JPG, JPEG veya PNG dosyası seçin.'); return;}
    if (!file.size || file.size > 10 * 1024 * 1024) {setUploadError('Dosya boş olmamalı ve en fazla 10 MB olmalıdır.'); return;}
    setValidating(true); const url = URL.createObjectURL(file);
    try {
      const image = new Image(); image.src = url; await image.decode(); if (token !== validationToken.current) return;
      if (Math.min(image.naturalWidth, image.naturalHeight) < 32 || image.naturalWidth * image.naturalHeight > 16_000_000) throw new Error('Görüntü en az 32 × 32 piksel ve en fazla 16 milyon piksel olmalıdır.');
      acceptFile({file, width: image.naturalWidth, height: image.naturalHeight});
    } catch (cause) {if (token === validationToken.current) setUploadError(cause instanceof Error && cause.message.startsWith('Görüntü en az') ? cause.message : 'Dosya okunamadı. Geçerli bir JPG veya PNG görüntüsü seçin.');}
    finally {URL.revokeObjectURL(url); if (token === validationToken.current) setValidating(false);}
  }
  function acceptFile(info:ImageInfo) {setImageInfo(info); setResult(null); setError(''); setSaved(false); setAnalysisId(''); setView('original'); closeModal();}
  function clearImage() {if (busy) return; setImageInfo(null); setResult(null); setError(''); setSaved(false); setView('original'); setAnalysisId('');}
  async function analyze() {
    if (!imageInfo || busy) return;
    setBusy('analysis'); setError(''); setResult(null); setSaved(false); setView('original');
    const body = analysisBody(imageInfo);
    try {
      const response = await fetch('/api/analyze', {method: 'POST', body});
      if (!response.ok) {const details = await response.json().catch(() => ({})); throw new Error(typeof details.detail === 'string' ? details.detail : 'Analiz tamamlanamadı. Lütfen yeniden deneyin.');}
      const next: Result = await response.json(); setResult(next); setAnalysisId(crypto.randomUUID()); setAnalysisDate(new Date().toISOString());
      setHeatModel(next.models.find(model => model.available && model.heatmap)?.name ?? 'resnet18');
      requestAnimationFrame(() => resultHeading.current?.focus({preventScroll: true}));
    } catch (cause) {setError(cause instanceof Error ? cause.message : 'Bağlantı kesildi. Lütfen yeniden deneyin.');}
    finally {setBusy(null);}
  }
  async function save() {
    if (!result || !imageInfo || busy || saved) return;
    setBusy('save'); setError(''); const record = {id: analysisId, date: analysisDate, image: imageInfo, result};
    try {await saveAnalysis(record); setHistory(previous => [record, ...previous.filter(item => item.id !== record.id)]); setSaved(true); setModal('saved');}
    catch {setError('Analiz kaydedilemedi. Tarayıcı depolama alanı dolu veya erişim kapalı olabilir.');}
    finally {setBusy(null);}
  }
  async function downloadPdf() {
    if (!imageInfo || busy) return;
    setBusy('pdf'); setError('');
    try {const body = analysisBody(imageInfo); const response = await fetch('/api/report', {method: 'POST', body}); if (!response.ok) throw new Error('PDF raporu oluşturulamadı. Lütfen yeniden deneyin.'); const url = URL.createObjectURL(await response.blob()); const link = document.createElement('a'); link.href = url; link.download = 'synapse-analiz-raporu.pdf'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);}
    catch (cause) {setError(cause instanceof Error ? cause.message : 'Rapor indirilemedi.');}
    finally {setBusy(null);}
  }
  function openRecord(record: SavedAnalysis) {if (busy) return; const {file,width,height}=record.image; setImageInfo({file,width,height}); setResult(record.result); setAnalysisId(record.id); setAnalysisDate(record.date); setSaved(true); setView('original'); setError(''); setHeatModel(record.result.models.find(model => model.available && model.heatmap)?.name ?? 'resnet18'); navigate('analysis');}
  async function removeRecord(id: string) {
    try {await deleteAnalysis(id); setHistory(previous => previous.filter(item => item.id !== id)); if (id === analysisId) setSaved(false);}
    catch {setHistoryError('Kayıt silinemedi. Tarayıcı depolama izinlerini kontrol edin.');}
  }
  const dayKey = (date: Date) => date.toLocaleDateString('en-CA', {timeZone: 'Europe/Istanbul'});
  const filtered = history.filter(record => {const start = dayKey(new Date(Date.now() - (dateFilter === 'week' ? 6 : 0) * 86400000)); return record.image.file.name.toLocaleLowerCase('tr-TR').includes(query.toLocaleLowerCase('tr-TR')) && (dateFilter === 'all' || dayKey(new Date(record.date)) >= start);});
  const pageCount = Math.max(1, Math.ceil(filtered.length / 6)), currentPage = Math.min(historyPage, pageCount), visibleHistory = filtered.slice((currentPage - 1) * 6, currentPage * 6);
  const disagree = result?.models.length === 2 && result.models.every(leadingClass) && leadingClass(result.models[0]) !== leadingClass(result.models[1]);
  return <div className="app-shell"><a className="skip-link" href="#main-content">İçeriğe geç</a>
    <aside className="sidebar"><button className="brand" onClick={() => navigate('analysis')}>synapse</button><div className="navigation-label">BEYİN MR ANALİZİ</div><nav aria-label="Ana menü">{navigation.map(item => <button key={item.id} className={'nav-item ' + (page === item.id ? 'selected' : '')} aria-current={page === item.id ? 'page' : undefined} onClick={() => navigate(item.id)}><img src={asset(page === item.id ? item.activeIcon : item.icon)} alt=""/><span>{item.label}</span></button>)}<button className="nav-item" onClick={() => setModal('about')}><img src={asset('ed595e76d602b7fe.svg')} alt=""/><span>Proje Bilgisi</span></button></nav><div className="sidebar-owner"><strong>Fırat Oskay</strong><span>Öğrenci projesi</span><small>v1.0 · Araştırma amaçlı</small></div></aside>
    <div className="workspace"><header className="topbar"><div className="breadcrumb"><span>Çalışma alanı</span><span>/</span><strong>{headings[page][0]}</strong></div><span className="research-badge">Araştırma kullanımı</span><button className="mobile-brand" onClick={() => navigate('analysis')}>synapse</button><button className="mobile-menu-button" aria-label="Menüyü aç" onClick={() => setModal('menu')}><img src={asset('250f9353be456703.svg')} alt=""/></button></header>
      <main id="main-content" className={'content page-' + page}><div className="page-heading"><h1>{headings[page][0]}</h1><p className="desktop-description">{headings[page][1]}</p><p className="mobile-description">{{analysis:'MR görüntüsü yükleyin, sonuçları karşılaştırın.',history:'Kaydedilen analizlerinize yeniden ulaşın.',comparison:'Aynı veri bölümü, iki farklı mimari.',dataset:'Sınıfları ve veri dağılımını inceleyin.'}[page]}</p></div>
        {loadError && <div className="alert" role="alert"><span>{loadError}</span><button className="text-button" onClick={() => void refresh()}><RefreshCw size={15}/>Tekrar dene</button></div>}{loading && <div className="loading-line" role="status"><LoaderCircle size={15} className="spin"/>Çalışma alanı yükleniyor…</div>}
        {page === 'analysis' && <><div className="analysis-layout"><section className="card viewer-card"><div className="viewer-heading"><h2>MR görüntüsü</h2><span className="info-badge">{imageInfo ? 'Yüklenen görüntü' : 'JPG / PNG'}</span></div>
          {imageInfo ? <><div className="file-details"><div><strong title={imageInfo.file.name}>{imageInfo.file.name}</strong><span>{size(imageInfo.file)} · {imageInfo.width} × {imageInfo.height} px</span></div><b>{imageInfo.file.name.split('.').pop()?.toUpperCase()}</b></div>
            <div className="tabs image-tabs" role="tablist" aria-label="Görüntü görünümü"><button role="tab" aria-selected={view === 'original'} className={view === 'original' ? 'active' : ''} onClick={() => setView('original')}>Orijinal</button><button role="tab" aria-selected={view === 'heatmap'} className={view === 'heatmap' ? 'active' : ''} disabled={!heatmapReady || busy === 'analysis'} onClick={() => setView('heatmap')}>Grad-CAM</button></div>
            <div className="mr-canvas"><img src={view === 'heatmap' ? activeHeatmap?.aligned_original : preview || undefined} alt={view === 'heatmap' ? 'Grad-CAM ile hizalanmış MR görüntüsü' : 'Yüklenen MR görüntüsü'}/>{view === 'heatmap' && heatmapReady && <img className="heatmap-overlay" src={activeHeatmap?.heatmap} style={{opacity: opacity / 100}} alt={`${modelName(heatModel)} Grad-CAM atıf haritası`}/>}<button className="expand-image" aria-label="Görüntüyü büyüt" onClick={() => setModal('image')}><Maximize2 size={17}/></button>{busy === 'analysis' && <div className="analysis-progress" role="status"><LoaderCircle className="spin" size={30}/><strong>Görüntü analiz ediliyor</strong><span>ResNet18 ve DenseNet121 çalışıyor. Bu işlem biraz sürebilir.</span></div>}</div>
            <fieldset className="heatmap-controls" disabled={!heatmapReady || busy === 'analysis'}><legend className="sr-only">Grad-CAM ayarları</legend><label className="model-select">Grad-CAM modeli<select aria-label="Grad-CAM modeli" value={heatModel} onChange={event => setHeatModel(event.target.value)}>{modelNames.map(name => <option key={name} value={name} disabled={!result?.models.find(model => model.name === name)?.heatmap}>{modelName(name)}</option>)}</select></label><label className="opacity-control">Saydamlık<input type="range" min="0" max="100" value={opacity} onChange={event => setOpacity(Number(event.target.value))}/><output>%{opacity}</output></label></fieldset>
            <div className="viewer-actions"><button className="button secondary" disabled={!!busy} onClick={openUpload}>Görüntüyü değiştir</button><button className="button primary" disabled={!!busy || !ready} onClick={() => void analyze()}>{busy === 'analysis' ? <><LoaderCircle size={16} className="spin"/>Analiz sürüyor</> : 'Analizi başlat'}</button></div><p className="viewer-note">{view === 'heatmap' ? `Grad-CAM • ${labels[activeHeatmap?.heatmap_class ?? activeHeatmap?.predicted_class ?? ''] ?? 'Sınıf bilinmiyor'} sınıfı için atıf haritası. Tümör sınırlarını göstermez.` : 'Görüntü sunucuya kaydedilmez. Geçmişe kayıt yalnızca isteğinizle yapılır.'}</p>
          </> : <><div className={'dropzone ' + (dragging ? 'dragging' : '')} onDragOver={event => {event.preventDefault(); setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={event => {event.preventDefault(); setDragging(false); void selectFile(event.dataTransfer.files[0]);}}><ArrowUp size={30}/><strong>MR görüntüsünü buraya bırakın</strong><p>veya cihazınızdan bir dosya seçin</p><button className="button primary" onClick={openUpload}>Dosya seç</button><small>JPG, JPEG veya PNG · En fazla 10 MB</small></div><p className="privacy-note">Yalnızca anonimleştirilmiş görüntüler yükleyin. Kişisel sağlık bilgisi içeren dosyalar kullanmayın.</p><button className="button primary full-width" disabled>Analizi başlat</button></>}
          {!loading && data && !ready && <p className="inline-error">Analiz için önce eğitilmiş bir modeli aktive edin.</p>}{error && modal !== 'report' && <div className="inline-error" role="alert">{error}</div>}
        </section>
        {result ? <section className="results-column" aria-labelledby="results-title"><h2 id="results-title" ref={resultHeading} tabIndex={-1}>Model sonuçları</h2>{result.compared && <p className="muted">Bu eski kayıt manuel seçimle oluşturuldu. Yeni analiz orijinal görüntüyü kullanır.</p>}{result.models.map(model => <ResultCard key={model.name} model={model}/>)}<div className="result-actions"><button className="button secondary" disabled={!!busy} onClick={clearImage}><img src={asset('d84c463dcba05b43.svg')} alt=""/>Yeni görüntü</button><button className="button primary" disabled={!!busy} onClick={() => setModal('report')}><img src={asset('fb8efc87cf832099.svg')} alt=""/>Rapor önizlemesi</button></div>{disagree && <div className="disagreement"><strong>Model sonuçları farklı</strong><p>En yüksek skorlu sınıflar farklı. Bu sonuçlar tıbbi karar için kullanılamaz.</p></div>}<div className="result-notice"><strong>Model çıktısı · Klinik tanı değildir</strong><p>Model olasılığı, tıbbi güven düzeyi değildir.</p></div></section> : <section className={"card results-empty " + (imageInfo && !busy ? "image-ready" : "")} aria-live="polite">{busy === 'analysis' ? <><LoaderCircle size={28} className="spin"/><h2>Analiz sürüyor</h2><p>Modellerin sonuçları hazırlanıyor.</p></> : imageInfo ? <><h2>Analiz için hazır</h2><p>Görüntü yüklendi. İki modelin tahminlerini görmek için analizi başlatın.</p><span className="ready-models">ResNet18 · DenseNet121</span></> : <><span className="empty-circle"/><h2>Sonuçlar burada görünecek</h2><p>Bir MR görüntüsü seçin ve analizi başlatın.</p></>}</section>}
        </div><div className="sr-only" role="status" aria-live="polite">{result ? 'Analiz tamamlandı. Model sonuçları hazır.' : ''}</div></>}
        {page === 'comparison' && <Comparison data={data}/>}{page === 'dataset' && <Dataset data={data}/>}
        {page === 'history' && <div className="history-page"><div className="history-filters"><label className="search-input"><Search size={16}/><input type="search" aria-label="Dosya adına göre ara" placeholder="Dosya adına göre ara" value={query} onChange={event => setQuery(event.target.value)}/></label><select aria-label="Tarih aralığı" value={dateFilter} onChange={event => setDateFilter(event.target.value)}><option value="all">Tarih aralığı · Tüm tarihler</option><option value="today">Bugün</option><option value="week">Son 7 gün</option></select></div><div className="history-count"><span>{filtered.length} kayıt gösteriliyor</span><span className="info-badge">Bu tarayıcıda saklanır</span></div>{historyError && <p className="inline-error" role="alert">{historyError}</p>}
          {visibleHistory.length ? <section className="history-table"><div className="history-table-head"><span>Görüntü / Dosya</span><span>Tarih</span><span>ResNet18 tahmini</span><span>DenseNet121 tahmini</span><span className="sr-only">İşlem</span></div>{visibleHistory.map(record => <article className="history-row" key={record.id}><div className="history-file"><Thumbnail file={record.image.file}/><div><strong title={record.image.file.name}>{record.image.file.name}</strong><span>{record.image.file.name.split('.').pop()?.toUpperCase()} · {size(record.image.file)}</span><span className="mobile-record-date">{dateText(record.date)}</span></div></div><time dateTime={record.date}>{dateText(record.date)}</time><div className="history-models">{modelNames.map(name => {const model = record.result.models.find(model => model.name === name); return <div className="history-prediction" key={name}><span className="mobile-model-label">{modelName(name)}</span><span className={'prediction-tag ' + (model?.uncertain ? '' : leadingClass(model) ?? '')}>{verdict(model)}</span></div>;})}</div><div className="history-row-actions"><button className="button secondary" disabled={!!busy} onClick={() => openRecord(record)}>Ayrıntıları aç →</button><button className="icon-button delete-button" aria-label={`${record.image.file.name} kaydını sil`} onClick={() => void removeRecord(record.id)}><Trash2 size={15}/></button></div></article>)}<div className="pagination"><span>{(currentPage - 1) * 6 + 1}–{Math.min(currentPage * 6, filtered.length)} / {filtered.length} kayıt</span><div><button className="button secondary" aria-label="Önceki sayfa" disabled={currentPage === 1} onClick={() => setHistoryPage(currentPage - 1)}>‹</button><span className="current-page">{currentPage}</span><button className="button secondary" aria-label="Sonraki sayfa" disabled={currentPage === pageCount} onClick={() => setHistoryPage(currentPage + 1)}>›</button></div></div></section> : <section className="card history-empty"><span className="empty-circle"/><h2>{history.length ? 'Aramanızla eşleşen kayıt yok' : 'Henüz kaydedilen analiz yok'}</h2><p>{history.length ? 'Dosya adını veya tarih filtresini değiştirmeyi deneyin.' : 'Bir görüntü analiz edin, rapor önizlemesinden analizi kaydedin.'}</p><button className="button primary" onClick={() => navigate('analysis')}>Görüntü analizine geç</button></section>}<p className="storage-note">Yalnızca “Analizi kaydet” ile eklediğiniz görüntüler ve sonuçlar bu cihazın tarayıcısında tutulur. Kayıtları çöp kutusuyla silebilirsiniz.</p>
        </div>}
        <footer className="page-footer">Synapse · Eğitim ve araştırma amaçlıdır. Sonuçlar tıbbi tanı yerine geçmez.</footer>
      </main>
    </div>
    <input ref={fileInput} className="sr-only" type="file" accept=".jpg,.jpeg,.png" tabIndex={-1} onChange={event => {void selectFile(event.target.files?.[0]); event.target.value = '';}}/>
    {modal && <div className="modal-backdrop" onMouseDown={event => {if (event.target === event.currentTarget) closeModal();}}><div ref={dialog} className={'modal modal-' + modal} role="dialog" aria-modal="true" aria-labelledby="modal-title"><div className="modal-header"><h2 id="modal-title">{{upload: 'MR görüntüsü seçin', report: 'Rapor önizlemesi', about: 'Proje bilgisi', menu: 'synapse', saved: 'Analiz kaydedildi', image: view === 'heatmap' ? `${modelName(heatModel)} · Grad-CAM` : 'MR görüntüsü'}[modal]}</h2><button className="icon-button close-button" data-autofocus aria-label="Pencereyi kapat" onClick={closeModal}><X size={15}/></button></div>
      {modal === 'upload' &&  <><p className="muted">JPG, JPEG veya PNG · En fazla 10 MB. Yalnızca anonim görüntüler seçin. Dosya yerel sunucuda işlenir.</p><button className={'upload-dialog-drop ' + (dragging ? 'dragging' : '')} onClick={() => fileInput.current?.click()} onDragOver={event => {event.preventDefault(); setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={event => {event.preventDefault(); setDragging(false); void selectFile(event.dataTransfer.files[0]);}}><ArrowUp size={30}/><span>Cihazınızdan bir dosya seçin</span></button><div className="example-file-section"><span>ÖRNEK DOSYA</span><button className="example-file-button" disabled={validating} onClick={() => void selectExample()}><img src={asset(examples[0])} alt="Temsili MR örneği"/><span><strong>temsili-beyin-mr.png</strong><small>Tasarımdan örnek görüntü · Sonuçlar modelden hesaplanır</small></span></button></div>{validating && <p className="loading-line" role="status"><LoaderCircle size={16} className="spin"/>Dosya kontrol ediliyor…</p>}{uploadError && <p className="inline-error" role="alert">{uploadError}</p>}<div className="modal-actions"><button className="button secondary" onClick={closeModal}>Vazgeç</button></div></>}
      {modal === 'menu' && <><nav className="mobile-navigation" aria-label="Mobil menü">{navigation.map(item => <button className="button secondary" key={item.id} onClick={() => navigate(item.id)}>{item.label}</button>)}<button className="button secondary" onClick={() => setModal('about')}>Proje Bilgisi</button></nav><p className="muted">Fırat Oskay · Öğrenci projesi</p></>}
      {modal === 'about' && <><h3 className="about-brand">Synapse</h3><h4>Beyin MR görüntüsü analizi</h4><p className="muted">ResNet18 ve DenseNet121 tahminlerini aynı çalışma alanında karşılaştırmaya yönelik öğrenci projesi.</p><p>Fırat Oskay</p><p className="muted">Eğitim ve araştırma amaçlıdır. Klinik kullanım için doğrulanmamıştır. Sonuçlar yerel modellerden alınır; veri seti görselleri temsili örneklerdir.</p><button className="button primary full-width" onClick={closeModal}>Çalışma alanına dön</button></>}
      {modal === 'report' && result && imageInfo && <><span className="report-label">SYNAPSE / GÖRÜNTÜ ANALİZİ</span><div className="report-file"><strong>{imageInfo.file.name}</strong><p>{dateText(analysisDate)} · Analiz #{analysisId.slice(0, 8).toUpperCase()}</p><span>{result.seconds.toFixed(2)} saniye · Yerel model sonuçları</span></div><div className="report-image"><img src={preview || undefined} alt="Rapordaki MR görüntüsü"/></div>{result.models.map(model => <div className="report-model" key={model.name}><strong>{modelName(model.name)} · {verdict(model)}</strong><p>{model.uncertain ? "Skor farkı düşük" : leadingClass(model) ? "En yüksek model skoru" : model.message}</p></div>)}<p className="muted">Bu belge eğitim ve araştırma amaçlıdır. Skorlar kişisel hastalık olasılığını göstermez, sonuçlar tıbbi tanı yerine geçmez.</p><p className="storage-note">Kaydederseniz görüntü ve sonuçlar yalnızca bu tarayıcıda saklanır.</p>{error && <p className="inline-error" role="alert">{error}</p>}<div className="modal-actions"><button className="button secondary" onClick={closeModal}>Analize dön</button><button className="button primary" disabled={!!busy || saved || !result.models.some(model => model.available && model.predicted_class)} onClick={() => void save()}>{busy === 'save' ? <LoaderCircle size={15} className="spin"/> : saved ? <Check size={15}/> : null}{saved ? 'Kaydedildi' : 'Analizi kaydet'}</button></div><button className="text-button pdf-download" title={result.compared ? "PDF için orijinal görüntüyü yeniden analiz edin" : undefined} disabled={!!busy || result.compared} onClick={() => void downloadPdf()}>{busy === 'pdf' ? <LoaderCircle size={15} className="spin"/> : <Download size={15}/>}PDF raporu indir</button></>}
      {modal === 'saved' && <><p>Görüntü ve iki modelin sonucu bu tarayıcıdaki geçmişe eklendi.</p><button className="button primary full-width" onClick={closeModal}>Tamam</button></>}
      {modal === 'image' && <div className="enlarged-image"><img src={view === 'heatmap' ? activeHeatmap?.aligned_original : preview || undefined} alt="Büyütülmüş MR görüntüsü"/>{view === 'heatmap' && <img className="heatmap-overlay" src={activeHeatmap?.heatmap} style={{opacity: opacity / 100}} alt="Grad-CAM atıf haritası"/>}</div>}
    </div></div>}
  </div>;
}
