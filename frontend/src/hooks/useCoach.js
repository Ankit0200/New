import axios from "axios";
import { useState } from "react";

const useCoach = () => {
  const [coachLoading, setCoachLoading] = useState(false);
  const [coachActive, setCoachActive] = useState(false);

  const startCoach = async (exerciseName) => {
    setCoachLoading(true);
    try {
      await axios.post('/api/coach/start', { exercise: exerciseName });
      setCoachActive(true);
      console.log(`AI Coach started for: ${exerciseName}`);
    } catch (error) {
      console.error('Error starting AI Coach:', error);
    } finally {
      setTimeout(() => {
        setCoachLoading(false);
      }, 4000);
    }
  };

  const stopCoach = async () => {
    try {
      await axios.post('/api/coach/stop');
      setCoachActive(false);
      console.log('AI Coach stopped');
    } catch (error) {
      console.error('Error stopping AI Coach:', error);
    }
  };

  return { coachLoading, coachActive, startCoach, stopCoach };
};

export default useCoach;
