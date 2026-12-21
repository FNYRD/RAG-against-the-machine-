import { useState } from "react";
import Intro from "./Intro.jsx";
import Chat from "./Chat.jsx"

function App() {
    const [introDone, setIntroDone] = useState(false)
    
    function handleFinish() {
        setIntroDone(true)
    }
    return (
        <>
            <Chat />
            {!introDone && <Intro onFinish={handleFinish} />}
        </>
    )
}

export default App