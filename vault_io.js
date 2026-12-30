// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=6c6263857a98';
import {Vault} from './vault_policy.js?v=6c6263857a98';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
