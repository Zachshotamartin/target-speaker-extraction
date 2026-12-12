import {useLayoutEffect, useState} from 'react';

export function useAudioUrl(blob) {
  const [url, setUrl] = useState(null);
  useLayoutEffect(() => {
    if (!blob) {setUrl(null); return;}
    const value = URL.createObjectURL(blob);
    setUrl(value);
    return () => URL.revokeObjectURL(value);
  }, [blob]);
  return url;
}
