import { useEffect, useRef, useState } from "react"

const API_URL = "http://127.0.0.1:1024"
const METHODS = ["lexical", "semantic", "hybrid"]
const K_MESSAGE = "K must be a whole number of 1 or more"

function Loading() {
    return (
        <div className="bubble loading">
            <span className="dot" />
            <span className="dot" />
            <span className="dot" />
        </div>
    )
}

function Bubble({ text, sources, sent, onGrow, onDone }) {
    const files = sources && [...new Set(sources.map((source) => source.file_path))]
    const [numberChar, setNumberChar] = useState(0)

    useEffect (() => {
        if (numberChar === text.length){
            onDone()
        }
    }, [numberChar])

    useEffect (() => {
        if (numberChar === text.length){
            return
        }
        const timer = setTimeout(() => setNumberChar(numberChar + 1), 20)
        return () => clearTimeout(timer)
    }, [numberChar, text])

    useEffect (() => {
        onGrow()      
    }, [numberChar])

    return (
        <div className={sent ? "bubble message sent" : "bubble message received"}>
            <p>{text.slice(0, numberChar)}</p>
            {files && (
                <details>
                    <summary>sources</summary>
                    <ul>
                        {files.length === 0 && <li>empty</li>}
                        {files.map((file) => <li key={file}>{file}</li>)}
                    </ul>
                </details>
            )}
        </div>
    )
}

async function request(path) {
    const response = await fetch(API_URL + path)
    const body = await response.json()
    if (!response.ok) {
        const detail = body.detail
        throw new Error(Array.isArray(detail) ? detail.map((item) => item.msg).join("\n") : detail)
    }
    return body
}

function answerMessages(body) {
    return [{ text: body.answer, sources: body.retrieved_sources }]
}

function searchMessages(body) {
    return body.retrieved_sources.map((source) => ({
        text: `${source.file_path}\nstart character: ${source.first_character_index}\nend character: ${source.last_character_index}`,
    }))
}

function healthMessages(body) {
    return [{ text: JSON.stringify(body, null, 2) }]
}

function Chat() {
    const [messages, setMessages] = useState([])
    const [textQuery, setTextQuery] = useState("")
    const [k, setK] = useState("5")
    const [method, setMethod] = useState("lexical")
    const [waiting, setWaiting] = useState(false)
    const [doneCount, setDoneCount] = useState(0)
    const list = useRef(null)

    function scrollDown() {
        list.current.scrollTo({ top: list.current.scrollHeight, behavior: "smooth" })
    }

    useEffect(() => {
        scrollDown()
    }, [messages, waiting])

    function addMessages(added) {
        setMessages((previous) => [...previous, ...added])
    }

    async function send(path, toMessages) {
        setWaiting(true)
        try {
            addMessages(toMessages(await request(path)))
        } catch (error) {
            addMessages([{ text: error.message }])
        } finally {
            setWaiting(false)
        }
    }

    function ask(route, toMessages) {
        if (waiting || textQuery.trim() === "") {
            return
        }
        if (!/^\d+$/.test(k) || Number(k) < 1) {
            alert(K_MESSAGE)
            return
        }
        addMessages([{ text: textQuery, sent: true }])
        setTextQuery("")
        send(`${route}?${new URLSearchParams({ query: textQuery, k, method })}`, toMessages)
    }

    function checkHealth() {
        if (!waiting) {
            send("/health", healthMessages)
        }
    }

    return (
        <main className="chat">
            <header className="chat-top">
                <label className="k">
                    K
                    <input className="field" inputMode="numeric" value={k} onChange={(event) => setK(event.target.value)} />
                </label>
                <div className="methods">
                    {METHODS.map((name) => (
                        <button key={name} className={name === method ? "control chosen" : "control"} onClick={() => setMethod(name)}>
                            {name}
                        </button>
                    ))}
                </div>
            </header>
            <div className="messages" ref={list}>
                {messages.slice(0, doneCount + 1).map((message, index) => <Bubble key={index} {...message} onGrow={scrollDown} onDone={() => setDoneCount(index + 1)} />)}
                {waiting && <Loading />}
            </div>
            <div className="composer">
                <input className="field" value={textQuery} onChange={(event) => setTextQuery(event.target.value)} />
                <button className="control" onClick={() => ask("/answer", answerMessages)}>answer</button>
                <button className="control" onClick={() => ask("/search", searchMessages)}>search</button>
                <button className="control" onClick={checkHealth}>health</button>
            </div>
        </main>
    )
}

export default Chat
