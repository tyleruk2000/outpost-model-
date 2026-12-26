import { expect, it } from 'vitest';
import type { RunInfo } from '../../api/types';
import { stepTitle } from '../microscope/index.steps';
import { nativeFixture } from './nativeFixtures';
it('labels child zero as before this run while keeping the ordinary untrained start distinct',()=>{
 const child=structuredClone(nativeFixture.start_response) as unknown as RunInfo;
 expect(stepTitle(child,0)).toBe('Before this run’s updates — saved step 0');
 expect(stepTitle({...child,config:{}},0)).toBe('Before training — saved step 0');
});
