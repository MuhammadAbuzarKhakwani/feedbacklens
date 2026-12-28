import { AnimatePresence, motion } from 'motion/react'
import type { ReactNode } from 'react'
import type { Answer, Batch, Report } from '../api'
import CountUp from './reactbits/CountUp'
import ShinyText from './reactbits/ShinyText'

const SENTIMENTS = ['positive', 'neutral', 'negative'] as const
const tone = (label: string) => ((SENTIMENTS as readonly string[]).includes(label) ? label : 'accent')
const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1)
const percent = (value: number) => Math.round(value * 100)

const CPU_NOTE = 'Ran on the CPU because no GPU was available, so this took a little longer.'

/** One labelled bar whose fill springs to its value. */
function Bar({ label, value, toneName, index }: { label: string; value: number; toneName: string; index: number }) {
  const width = `${Math.min(1, Math.max(0, value)) * 100}%`
  return (
    <div className="bar">
      <span className="bar-label">{capitalize(label)}</span>
      <span className="bar-track">
        <motion.span
          className={`bar-fill tone-${toneName}`}
          initial={{ width: 0 }}
          animate={{ width }}
          transition={{ type: 'spring', stiffness: 120, damping: 22, delay: 0.05 * index }}
        />
      </span>
      <span className="bar-value">{percent(value)}%</span>
    </div>
  )
}

function Section({ title, children, delay }: { title: string; children: ReactNode; delay: number }) {
  return (
    <motion.section
      className="section"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay }}
    >
      <h3>{title}</h3>
      {children}
    </motion.section>
  )
}

function Notes({ notes }: { notes: string[] }) {
  return (
    <>
      {notes.map((note) => (
        <p className="note" key={note}>
          {note}
        </p>
      ))}
    </>
  )
}

function ReportView({ report, usedCpu }: { report: Report; usedCpu: boolean }) {
  const { sentiment, topics, summary } = report
  const ordered = [
    ...SENTIMENTS.filter((name) => name in sentiment.scores),
    ...Object.keys(sentiment.scores).filter((name) => !(SENTIMENTS as readonly string[]).includes(name)),
  ]
  const facts = [
    ['Main topic', capitalize(topics[0]?.label ?? 'none')],
    ['Language', report.language.name],
    ['Length', `${report.words} word${report.words === 1 ? '' : 's'}`],
  ]
  return (
    <div>
      <div className={`verdict tone-${tone(sentiment.label)}`}>
        <span className="dot" />
        <div>
          <p className="verdict-label">{capitalize(sentiment.label)}</p>
          <p className="verdict-sub">
            <CountUp to={percent(sentiment.confidence)} duration={0.9} trigger="load" suffix="%" /> confidence
          </p>
        </div>
      </div>
      <dl className="facts">
        {facts.map(([name, value]) => (
          <div key={name}>
            <dt>{name}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <Section title="Sentiment" delay={0.05}>
        {ordered.map((name, i) => (
          <Bar key={name} label={name} value={sentiment.scores[name]} toneName={tone(name)} index={i} />
        ))}
      </Section>
      <Section title="Topics" delay={0.12}>
        {topics.map((topic, i) => (
          <Bar key={topic.label} label={topic.label} value={topic.score} toneName="accent" index={i} />
        ))}
      </Section>
      {summary && (
        <Section title="Summary" delay={0.2}>
          <p className="summary">{summary.text}</p>
          <p className="meta">
            {summary.summary_words} words, down from {summary.original_words} ({percent(summary.compression)}%
            shorter)
          </p>
        </Section>
      )}
      <Notes notes={[...report.notes, ...(usedCpu ? [CPU_NOTE] : [])]} />
    </div>
  )
}

function Tile({ label, toneName, children }: { label: string; toneName: string; children: ReactNode }) {
  return (
    <div className="tile">
      <p className="tile-label">
        <span className={`dot tone-${toneName}`} />
        {label}
      </p>
      <p className="tile-value">{children}</p>
    </div>
  )
}

function BatchView({ batch, usedCpu }: { batch: Batch; usedCpu: boolean }) {
  const share = (name: string) => (batch.succeeded ? (batch.sentiment_counts[name] ?? 0) / batch.succeeded : 0)
  const topTopic = Object.entries(batch.topic_counts).sort((a, b) => b[1] - a[1])[0]?.[0]
  const notes = [
    ...(batch.failed
      ? [`${batch.failed} review${batch.failed === 1 ? '' : 's'} could not be analysed. The reason is shown on its row.`]
      : []),
    ...(usedCpu ? [CPU_NOTE] : []),
  ]
  return (
    <div>
      <div className="tiles">
        <Tile label="Analysed" toneName="accent">
          <CountUp to={batch.succeeded} duration={0.7} trigger="load" /> of {batch.total}
        </Tile>
        {SENTIMENTS.map((name) => (
          <Tile key={name} label={capitalize(name)} toneName={name}>
            <CountUp to={percent(share(name))} duration={0.9} trigger="load" suffix="%" />
          </Tile>
        ))}
        {topTopic && (
          <Tile label="Most discussed" toneName="accent">
            {capitalize(topTopic)}
          </Tile>
        )}
      </div>
      <Notes notes={notes} />
      <ul className="rows">
        {batch.items.map((item, i) => (
          <motion.li
            key={item.index}
            className="row"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25, delay: Math.min(i, 12) * 0.04 }}
          >
            <span className="row-index">{item.index}</span>
            <p className="row-text">{item.text}</p>
            {item.report ? (
              <div className="row-tags">
                <span className={`pill tone-${tone(item.report.sentiment.label)}`}>
                  <span className="dot" />
                  {capitalize(item.report.sentiment.label)} {percent(item.report.sentiment.confidence)}%
                </span>
                <span className="pill">{capitalize(item.report.topics[0]?.label ?? 'none')}</span>
              </div>
            ) : (
              <p className="row-error">{item.error}</p>
            )}
          </motion.li>
        ))}
      </ul>
    </div>
  )
}

function Loading() {
  return (
    <div className="loading" role="status">
      <ShinyText text="Analysing" color="var(--muted)" shineColor="var(--text)" speed={1.6} />
      <div className="skeleton" style={{ width: '45%', height: 28 }} />
      <div className="skeleton" style={{ width: '100%' }} />
      <div className="skeleton" style={{ width: '88%' }} />
      <div className="skeleton" style={{ width: '94%' }} />
      <div className="skeleton" style={{ width: '70%' }} />
    </div>
  )
}

export type PanelState<T> =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; run: number; answer: Answer<T> }

const fade = {
  initial: { opacity: 0, y: 6 },
  animate: { opacity: 1, y: 0 },
  exit: { opacity: 0, y: -6 },
  transition: { duration: 0.2 },
}

function Panel<T>({
  state,
  idleTitle,
  idleText,
  render,
}: {
  state: PanelState<T>
  idleTitle: string
  idleText: string
  render: (result: T, usedCpu: boolean) => ReactNode
}) {
  const key = state.status === 'done' ? `done-${state.run}` : state.status
  let content: ReactNode
  if (state.status === 'idle') {
    content = (
      <div className="empty">
        <p className="empty-title">{idleTitle}</p>
        <p>{idleText}</p>
      </div>
    )
  } else if (state.status === 'loading') {
    content = <Loading />
  } else if (!state.answer.ok || state.answer.result === null) {
    content = (
      <div className="alert" role="alert">
        <p className="alert-title">This text could not be analysed</p>
        <p>{state.answer.error}</p>
      </div>
    )
  } else {
    content = render(state.answer.result, state.answer.used_cpu)
  }
  return (
    <div aria-live="polite">
      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={key} {...fade}>
          {content}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}

export function ReportPanel({ state }: { state: PanelState<Report> }) {
  return (
    <Panel
      state={state}
      idleTitle="No analysis yet"
      idleText="Paste a review and press Analyse, or pick one of the examples."
      render={(report, usedCpu) => <ReportView report={report} usedCpu={usedCpu} />}
    />
  )
}

export function BatchPanel({ state }: { state: PanelState<Batch> }) {
  return (
    <Panel
      state={state}
      idleTitle="No batch analysed yet"
      idleText="Enter one review per line and press Analyse all."
      render={(batch, usedCpu) => <BatchView batch={batch} usedCpu={usedCpu} />}
    />
  )
}
