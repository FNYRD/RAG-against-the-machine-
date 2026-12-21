import { useState } from "react";

function Intro({ onFinish }){
    const [fading, setFading] = useState(false)
    function handleTimeUpdate(event) {
        if(event.currentTarget.currentTime >= 12) {setFading(true)}
    }
    function handleLoadedData(event) {
        event.currentTarget.play().catch(onFinish)
    }
    function handleSkip() {
        setFading(true)
    }
    function handleTransitionEnd(event) {
        if(event.target === event.currentTarget) { onFinish() }
    }
    return (
        <div onTransitionEnd={handleTransitionEnd} className={ fading? "intro fading" : "intro" }>
            <video src="/intro.mp4" muted autoPlay playsInline onTimeUpdate={handleTimeUpdate} onError={onFinish} onLoadedData={handleLoadedData}/>
            <button className="skip" onClick={handleSkip}>skip</button>
        </div>
    )
}
export default Intro