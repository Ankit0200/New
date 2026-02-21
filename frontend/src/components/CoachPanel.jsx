import { AiOutlineLoading3Quarters } from "react-icons/ai";
import { BsMicFill, BsCameraVideoFill } from "react-icons/bs";

const CoachPanel = ({ coachActive, coachLoading, onStart, onStop }) => {
  return (
    <div className="bg-[#1e1e1e] rounded-xl p-5 shadow-md shadow-black/40 border border-[#333]">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <div
            className={`w-3 h-3 rounded-full ${
              coachActive
                ? "bg-green-400 shadow-[0_0_8px_rgba(74,222,128,0.6)] animate-pulse"
                : "bg-gray-600"
            }`}
          />
          <h3 className="text-[#ff80ab] font-bold text-lg">AI Coach</h3>
        </div>
        {coachActive && (
          <span className="text-green-400 text-xs font-medium bg-green-400/10 px-2 py-1 rounded-full">
            LIVE
          </span>
        )}
      </div>

      {!coachActive && !coachLoading && (
        <div className="mb-4">
          <p className="text-gray-400 text-sm leading-relaxed">
            Activate the AI Coach for real-time voice guidance powered by Gemini.
            It will watch your form through the webcam and give spoken corrections.
          </p>
          <div className="flex items-center gap-4 mt-3 text-gray-500 text-xs">
            <span className="flex items-center gap-1">
              <BsCameraVideoFill /> Webcam
            </span>
            <span className="flex items-center gap-1">
              <BsMicFill /> Voice
            </span>
          </div>
        </div>
      )}

      {coachActive && (
        <div className="mb-4 bg-[#262629] rounded-lg p-3">
          <p className="text-gray-300 text-sm">
            🎙️ Coach is listening and watching. Speak to ask questions!
          </p>
          <p className="text-gray-500 text-xs mt-1">
            Press <kbd className="bg-[#333] px-1.5 py-0.5 rounded text-gray-300">Q</kbd> in
            the video window to stop.
          </p>
        </div>
      )}

      {coachLoading ? (
        <div className="flex items-center justify-center gap-3 py-3">
          <AiOutlineLoading3Quarters className="animate-spin text-[#ff80ab] w-5 h-5" />
          <span className="text-gray-300 text-sm">Starting AI Coach...</span>
        </div>
      ) : coachActive ? (
        <button
          onClick={onStop}
          className="w-full py-2.5 rounded-lg font-semibold text-sm bg-red-500/20 text-red-400 border border-red-500/30 hover:bg-red-500/30 transition-all duration-200"
        >
          Stop AI Coach
        </button>
      ) : (
        <button
          onClick={onStart}
          className="w-full py-2.5 rounded-lg font-semibold text-sm bg-[#ff80ab] text-black hover:bg-pink-400 transition-all duration-200 shadow-md shadow-pink-500/20"
        >
          Start AI Coach
        </button>
      )}
    </div>
  );
};

export default CoachPanel;
