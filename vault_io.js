// Reuse Keel's detached 38-channel packets, calibrated Z16 and odometry.
import {KeelController} from './keel_io.js?v=a3a00367c864';
import {Vault} from './vault_policy.js?v=a3a00367c864';

export class VaultController extends KeelController {
  constructor(weights){super(weights,Vault)}
}
