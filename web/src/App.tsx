import { MotionConfig, motion } from 'motion/react'
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { analyze, analyzeBatch, LIMITS, type Answer, type Batch, type Report } from './api'
import { BatchPanel, ReportPanel, type PanelState } from './components/Results'
import BlurText from './components/reactbits/BlurText'
import SpotlightCard from './components/reactbits/SpotlightCard'

const DEFAULT_TOPICS = 'product quality, price, delivery, customer service, ease of use'
const REPO_URL = 'https://github.com/MuhammadAbuzarKhakwani/feedbacklens'
const SPACE_URL = 'https://huggingface.co/spaces/Johnthedon/feedbacklens'

const EXAMPLES = [
  {
    label: 'Mixed product review',
    topics: DEFAULT_TOPICS,
    text:
      'I ordered the wireless headphones two weeks ago. The sound quality is honestly amazing for the price ' +
      'and the battery lasts for days. However, the delivery was a mess: the courier missed two delivery slots ' +
      'and the box arrived dented. When I contacted support they apologised straight away and refunded the ' +
      'shipping fee, which I appreciated. I would buy from this shop again, but I hope they change their courier.',
  },
  {
    label: 'App complaint',
    topics: DEFAULT_TOPICS,
    text: 'Absolutely terrible. The app crashes every time I try to log in.',
  },
  {
    label: 'Course feedback',
    topics: 'teaching quality, course content, facilities, assessment',
    text: 'The course content was fine, nothing special. Lectures started on time.',
  },
  {
    label: 'French text',
    topics: DEFAULT_TOPICS,
    text: 'Ce produit est vraiment excellent, je le recommande à tout le monde.',
  },
]

const BATCH_EXAMPLE = [
  'Great laptop, the screen is gorgeous and it is very fast.',
  'Delivery took three weeks and nobody answered my emails.',
  'It works. Does what it says on the box.',
  'Way too expensive for what you get.',
  'Support solved my problem in five minutes, brilliant service!',
].join('\n')

type Mode = 'single' | 'batch'
const MODES: { id: Mode; label: string }[] = [
  { id: 'single', label: 'Single review' },
  { id: 'batch', label: 'Batch' },
]

function usePrefersDark() {
  const query = '(prefers-color-scheme: dark)'
  const [dark, setDark] = useState(() => window.matchMedia(query).matches)
  useEffect(() => {
    const media = window.matchMedia(query)
    const update = () => setDark(media.matches)
    media.addEventListener('change', update)
    return () => media.removeEventListener('change', update)
  }, [])
  return dark
}

/** Runs one request at a time: starting a new one cancels the previous. */
function useRequest<T>() {
  const [state, setState] = useState<PanelState<T>>({ status: 'idle' })
  const controller = useRef<AbortController | null>(null)
  const runs = useRef(0)

  const start = async (request: (signal: AbortSignal) => Promise<Answer<T>>) => {
    controller.current?.abort()
    const current = new AbortController()
    controller.current = current
    const run = ++runs.current
    setState({ status: 'loading' })
    try {
      const answer = await request(current.signal)
      if (run === runs.current) setState({ status: 'done', run, answer })
    } catch {
      /* aborted: a newer request has taken over */
    }
  }
  const reset = () => {
    controller.current?.abort()
    runs.current++
    setState({ status: 'idle' })
  }
  return { state, start, reset }
}

export default function App() {
  const dark = usePrefersDark()
  const [mode, setMode] = useState<Mode>('single')
  const [text, setText] = useState('')
  const [topics, setTopics] = useState(DEFAULT_TOPICS)
  const [includeSummary, setIncludeSummary] = useState(true)
  const [reviews, setReviews] = useState(BATCH_EXAMPLE)
  const single = useRequest<Report>()
  const batch = useRequest<Batch>()

  const tooLong = text.length > LIMITS.maxChars
  const reviewCount = reviews.split('\n').filter((line) => line.trim()).length
  const busy = mode === 'single' ? single.state.status === 'loading' : batch.state.status === 'loading'

  const run = (override?: { text: string; topics: string }) => {
    if (mode === 'single') {
      const t = override?.text ?? text
      const tp = override?.topics ?? topics
      void single.start((signal) => analyze(t, tp, includeSummary, signal))
    } else {
      void batch.start((signal) => analyzeBatch(reviews, topics, signal))
    }
  }
  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    run()
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) run()
  }
  const pickExample = (example: (typeof EXAMPLES)[number]) => {
    setText(example.text)
    setTopics(example.topics)
    run(example)
  }

  return (
    <MotionConfig reducedMotion="user">
      <div className="page">
        <header className="topbar">
          <a className="wordmark" href="./">
            <span className="wordmark-mark" aria-hidden="true" />
            Feedback Insight
          </a>
          <nav>
            <a href={SPACE_URL} target="_blank" rel="noopener">
              Gradio app
            </a>
            <a href={REPO_URL} target="_blank" rel="noopener">
              Source code
            </a>
          </nav>
        </header>

        <section className="hero">
          <h1>
            <BlurText text="Understand what your customers are telling you" animateBy="words" delay={60} trigger="load" />
          </h1>
          <p>
            Paste a review to see how the writer feels, what they are talking about, and the short version. Four
            open Hugging Face models do the reading.
          </p>
        </section>

        <div className="segmented" role="tablist" aria-label="Analysis mode">
          {MODES.map((item) => (
            <button
              key={item.id}
              role="tab"
              type="button"
              aria-selected={mode === item.id}
              className={mode === item.id ? 'segment active' : 'segment'}
              onClick={() => setMode(item.id)}
            >
              {mode === item.id && (
                <motion.span
                  layoutId="segment-pill"
                  className="segment-pill"
                  transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                />
              )}
              <span className="segment-text">{item.label}</span>
            </button>
          ))}
        </div>

        <main className={mode === 'single' ? 'grid' : 'grid grid-batch'}>
          <form className="card form" onSubmit={onSubmit}>
            {mode === 'single' ? (
              <label className="field">
                <span className="field-head">
                  <span className="field-label">Feedback</span>
                  <span className={tooLong ? 'counter over' : 'counter'}>
                    {text.length.toLocaleString()} / {LIMITS.maxChars.toLocaleString()}
                  </span>
                </span>
                <textarea
                  value={text}
                  onChange={(event) => setText(event.target.value)}
                  onKeyDown={onKeyDown}
                  rows={9}
                  placeholder="Paste a review, comment or support message in English"
                />
              </label>
            ) : (
              <label className="field">
                <span className="field-head">
                  <span className="field-label">Reviews</span>
                  <span className={reviewCount > LIMITS.maxBatch ? 'counter over' : 'counter'}>
                    {reviewCount} / {LIMITS.maxBatch}
                  </span>
                </span>
                <textarea
                  value={reviews}
                  onChange={(event) => setReviews(event.target.value)}
                  onKeyDown={onKeyDown}
                  rows={8}
                  placeholder="One review per line"
                />
              </label>
            )}

            <label className="field">
              <span className="field-head">
                <span className="field-label">Topics to look for</span>
              </span>
              <input type="text" value={topics} onChange={(event) => setTopics(event.target.value)} />
              <span className="hint">Separate topics with commas. Use any topics you like, up to {LIMITS.maxTopics}.</span>
            </label>

            {mode === 'single' && (
              <label className="check">
                <input
                  type="checkbox"
                  checked={includeSummary}
                  onChange={(event) => setIncludeSummary(event.target.checked)}
                />
                Include a summary
              </label>
            )}

            <div className="actions">
              <motion.button type="submit" className="button primary" disabled={busy} whileTap={{ scale: 0.98 }}>
                {busy ? 'Analysing…' : mode === 'single' ? 'Analyse' : 'Analyse all'}
              </motion.button>
              <button
                type="button"
                className="button"
                onClick={() => {
                  if (mode === 'single') {
                    setText('')
                    single.reset()
                  } else {
                    setReviews('')
                    batch.reset()
                  }
                }}
              >
                Clear
              </button>
            </div>

            {mode === 'single' && (
              <div className="examples">
                <p className="hint">Try an example</p>
                <div className="chips">
                  {EXAMPLES.map((example) => (
                    <button type="button" className="chip" key={example.label} onClick={() => pickExample(example)}>
                      {example.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </form>

          <SpotlightCard
            className="card result"
            theme={dark ? 'dark' : 'light'}
            spotlightColor={dark ? '#60a5fa' : '#2563eb'}
            intensity={dark ? 0.12 : 0.07}
          >
            {mode === 'single' ? <ReportPanel state={single.state} /> : <BatchPanel state={batch.state} />}
          </SpotlightCard>
        </main>

        <footer className="footer">
          <p>Built for the SE321L Software Construction and Development lab. No text is stored.</p>
          <p>
            Interface components from{' '}
            <a href="https://reactbits.dev" target="_blank" rel="noopener">
              React Bits
            </a>{' '}
            and{' '}
            <a href="https://motion.dev" target="_blank" rel="noopener">
              Motion
            </a>
            .
          </p>
        </footer>
      </div>
    </MotionConfig>
  )
}
